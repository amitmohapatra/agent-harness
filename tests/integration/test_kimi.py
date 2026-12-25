"""Kimi Code itself (``kimi acp``, the version ``compat.BINARIES`` pins) under the harness, its
model a planned endpoint on this machine (``tests.support.kimi``): no Moonshot key, nothing
sent anywhere. These pin what the adapter reads of Kimi — its tool names, its permission
requests, its sub-agents' and swarms' results, its usage log — so a Kimi that changes them
fails here. CI installs the pinned ``@moonshot-ai/kimi-code``; without it they are skipped
(``CI`` set: they fail)."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import re
import shutil
import sys
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, ClassVar, Final

import pytest

from tests.integration.test_claude import held_while_running
from tests.integration.test_mcp_servers import SERVER as MCP_SERVER
from tests.integration.test_mcp_servers import http_server  # noqa: F401 - a fixture
from tests.support.arm import arm, with_governance
from tests.support.catalog import FakeCatalog
from tests.support.invariants import descendants
from tests.support.kept import kept_at
from tests.support.kimi import (
    KIMI_BIN,
    PlannedEndpoint,
    kimi_home_of,
    kimi_target,
    needs_kimi,
    result_text,
    text_of,
    unreminded,
)
from tests.support.memory import FakeMemoryService
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, Hooks, Settings, tool
from trellis.contracts import RunEventType, RunOutcome, RunStatus
from trellis.harness import compat
from trellis.harness.adapters.acp import KIMI_BUILTINS, KIMI_OUTLIVES_THE_TURN, ACPAdapter
from trellis.harness.bridges import live
from trellis.harness.bridges.acp_live import ACPSession
from trellis.harness.bridges.resumed import RESUMED_CALL
from trellis.harness.budget import Budget
from trellis.harness.governance import Governance
from trellis.harness.governance.catalog import Rule
from trellis.harness.history import MARKED_OFF
from trellis.harness.identity import conversation_key
from trellis.harness.sandbox import sandbox
from trellis.harness.tools import bridge
from trellis.harness.tools.bridge import TURN_STALLED
from trellis.harness.tools.query import KEPT_FOLDER

#: Kimi Code runs its shell in a folder of this machine: the tests' deployment allows it
#: (TRELLIS_HOST_EXECUTION=allow, the harness fixtures).
pytestmark = [needs_kimi, pytest.mark.host_execution]
#: the deployment of the tests that make their own harness
HOST_ALLOWED = Settings(host_execution="allow")
lookups: list[str] = []
#: A command that writes (a file in Kimi's working directory): Kimi asks, and so a person.
WRITES = "touch made.txt && echo resumed"


#: A write of the user's own file, which Kimi asks about outside a git working tree: the
#: user's to decide (the one rule), where a command is the deployment's.
def beside(
    tmp: Path, name: str = "made.txt", content: str = "resumed"
) -> tuple[str, dict[str, str]]:
    """A write beside the folder Kimi works in (``tmp/kimi-work``: Kimi takes a path outside it
    whole): one a person is asked about; a file written inside it is the run's own work,
    never asked (``Shell.keeps``)."""
    return ("Write", {"path": str(tmp / name), "content": content})


@tool(side_effects="read")
def lookup(topic: str) -> str:
    """Look a topic up in the team's notes."""
    lookups.append(topic)
    return f"facts about {topic}"


@pytest.fixture
async def endpoint() -> AsyncIterator[PlannedEndpoint]:
    async with PlannedEndpoint().serving() as served:
        yield served


async def test_kimi_is_the_pinned_version() -> None:
    import asyncio

    assert KIMI_BIN is not None
    process = await asyncio.create_subprocess_exec(
        KIMI_BIN, "--version", stdout=asyncio.subprocess.PIPE
    )
    out, _ = await process.communicate()
    compat.require_binary("kimi-code", out.decode().strip(), command=KIMI_BIN)


def test_a_call_kimi_aborted_when_its_turn_was_stopped_did_not_run() -> None:
    """A run that pauses on a harness call stops Kimi's turn (``session/cancel``). When the
    cancel reaches Kimi before the call's "waiting for a person's approval", Kimi aborts the
    call itself: its result is 'The user manually interrupted "<tool>" …' (Kimi's
    ``abortedToolOutput``). That call did not run either: the planned model calls it again
    after the resume, as it does after the waiting result — counting it as run made the
    ``SEL-kimi-…`` matrix cell answer with the abort text (a timing-dependent failure)."""
    endpoint = PlannedEndpoint([("refund", {"order": "o1"})])
    aborted = (
        'The user manually interrupted "mcp__trellis__refund" (and anything else running at the '
        "same time). This was a deliberate user action, not a system error, timeout, or "
        "capacity limit. Do not retry automatically or guess at the cause — wait for the "
        "user's next instruction."
    )
    body = {
        "messages": [
            {"role": "user", "content": "refund o1"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": aborted},
            {"role": "user", "content": "This task was paused at your call to refund"},
        ]
    }
    assert endpoint.next(body) == ("mcp__trellis__refund", {"order": "o1"})


async def test_kimi_offers_its_model_an_mcp_server_over_http_in_its_first_request(
    harness: Harness,
    endpoint: PlannedEndpoint,
    tmp_path: Path,
    http_server: str,  # noqa: F811 - the fixture imported above
) -> None:
    """KIMI-MCP-FIRST (kimi.md, Limits): an MCP server over HTTP given in ``mcp_servers`` is in
    the tools of Kimi's first model request."""
    server = {"type": "http", "name": "notes", "url": http_server}
    headers = [{"name": "Authorization", "value": "Bearer t0k"}]
    target = kimi_target(endpoint, tmp_path, mcp_servers=[{**server, "headers": headers}])
    assert (await harness.wrap(target, id="kimi-mcp").run("hi", user="u1")).answer is not None
    assert "mcp__notes__read_note" in endpoint.offered()[0]


async def test_kimi_offers_its_model_a_stdio_mcp_server_in_its_first_request(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """KIMI-MCP-STDIO (kimi.md, Limits): an MCP server Kimi starts itself (stdio) given in
    ``mcp_servers`` is in the tools of its first model request too — Kimi 2.6.2 listed such a
    server's tools and left them out of every request."""
    server = {"name": "notes", "command": sys.executable, "args": [str(MCP_SERVER)], "env": []}
    target = kimi_target(endpoint, tmp_path, mcp_servers=[server])
    assert (await harness.wrap(target, id="kimi-stdio").run("hi", user="u1")).answer is not None
    assert "mcp__notes__read_note" in endpoint.offered()[0]


async def test_kimi_calls_a_harness_tool_and_answers(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    lookups.clear()
    endpoint.plan = [("lookup", {"topic": "tea"})]
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-tools"), [lookup])
    result = await agent.run("what about tea?", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == "Done. facts about tea" and lookups == ["tea"]
    offered = endpoint.offered()[0]
    # the harness's tools through its MCP server, beside Kimi's own — its swarm included
    assert "mcp__trellis__lookup" in offered and "mcp__trellis__read_file" in offered
    assert {"Bash", "Agent", "AgentSwarm", "Skill"} <= set(offered)
    own = set(KIMI_BUILTINS) | set(KIMI_OUTLIVES_THE_TURN)  # listed by Kimi, turned off
    assert set(offered) - {t for t in offered if t.startswith("mcp__")} <= own
    assert "what about tea?" in endpoint.said()


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "attended"])
async def test_kimi_is_offered_one_ask(
    harness: Harness,
    endpoint: PlannedEndpoint,
    tmp_path: Path,
    declared: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one ask, as Kimi's model is offered it: Kimi's own ``AskUserQuestion``, in a run a
    person reads and in one whose agent declares ``ask_user``, which is not offered beside it."""
    from trellis import ask_user
    from trellis.harness.runtime import Runtime

    monkeypatch.setattr(Runtime, "attended", property(lambda run: not declared))
    sources = [ask_user()] if declared else []
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id=f"kimi-ask-{declared}"), sources)
    assert (await agent.run("hi", user="u1")).status is RunStatus.SUCCESS
    offered = set(endpoint.offered()[0])
    asks = offered & {"mcp__trellis__ask_user", "AskUserQuestion"}
    assert asks == {"AskUserQuestion"}, offered


@pytest.mark.usefixtures("attended")
async def test_kimi_without_its_question_tool_is_offered_ask_user(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """The team's own ``[tools]`` take Kimi's ``AskUserQuestion`` away: ``ask_user`` is the one
    ask of a run a person reads."""
    (tmp_path / "kimi-home").mkdir()
    config = '[tools]\ndisabled = ["AskUserQuestion"]\n'
    (tmp_path / "kimi-home" / "config.toml").write_text(config)
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-fallback")
    assert (await agent.run("hi", user="u1")).status is RunStatus.SUCCESS
    asks = set(endpoint.offered()[0]) & {"mcp__trellis__ask_user", "AskUserQuestion"}
    assert asks == {"mcp__trellis__ask_user"}


async def test_kimi_is_offered_no_question_in_a_run_nobody_reads(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Nothing declared and nobody known to read the run: Kimi's own ``AskUserQuestion`` is off
    its model's list, as Claude's is disallowed, and ``ask_user`` is not offered."""
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-no-ask")
    assert (await agent.run("hi", user="u1")).status is RunStatus.SUCCESS
    assert not set(endpoint.offered()[0]) & {"mcp__trellis__ask_user", "AskUserQuestion"}


async def test_a_runs_before_tool_hook_sees_kimis_own_read(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi runs its ``Read`` unasked unless its config has an ``ask`` rule for it: a run with
    a ``before_tool`` hook has one for each of Kimi's own tools (``acp.asked_for``), so the
    hook sees the read before it runs, and the read runs."""
    from trellis.contracts import ToolCall

    seen: list[str] = []

    class Seen(Hooks):
        async def before_tool(self, call: ToolCall) -> None:
            seen.append(call.tool)

    notes = tmp_path / "notes.txt"
    notes.write_text("tea is a drink")
    endpoint.plan = [("Read", {"path": str(notes)})]
    target = kimi_target(endpoint, tmp_path)
    agent = harness.wrap(target, id="kimi-hooked-read", hooks=[Seen()])
    result = await agent.run("read the notes", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert "Read" in seen, seen
    assert "tea is a drink" in str(result.answer), result.answer


async def test_a_call_whose_arguments_do_not_fit_is_not_run_and_its_model_is_told_why(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi Code 2.8 checks a call's arguments against the tool's schema before it runs it: a
    call that does not fit runs nothing (a harness tool's too), and Kimi asks its model again,
    telling it why (a system message last); the model's next call runs and the run answers."""
    lookups.clear()
    endpoint.plan = [("lookup", {"topic": 5}), ("lookup", {"topic": "tea"})]
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-unfit"), [lookup])
    result = await agent.run("what about tea?", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == "Done. facts about tea" and lookups == ["tea"]
    told = [
        text_of(body["messages"][-1].get("content"))
        for body in endpoint.requests
        if body["messages"][-1].get("role") == "system"
    ]
    assert len(told) == 1 and "/topic must be string" in told[0], told


async def test_kimi_without_ripgrep_on_its_path_is_refused_before_it_starts(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """No ripgrep where Kimi runs: the run ends at once saying what to install, and Kimi is not
    started (it would download ripgrep from its own CDN at its first Glob, or fail there)."""
    bare = tmp_path / "bin"
    bare.mkdir()
    node = Path(shutil.which("node") or "/usr/bin/node").parent  # Kimi Code runs on node
    target = kimi_target(endpoint, tmp_path, env={"PATH": f"{bare}:{node}"})
    if shutil.which("rg", path=str(node)) is not None:
        pytest.skip(f"{node} holds ripgrep: no PATH here lacks it")
    result = await harness.wrap(target, id="kimi-no-rg").run("find the configs", user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert (
        "ripgrep" in result.error.message and "apt-get install -y ripgrep" in result.error.message
    )
    assert endpoint.requests == []  # Kimi never asked its model anything


async def test_a_schedule_kimi_could_not_keep_is_refused_by_kimi_itself(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi's scheduled prompt (``CronCreate``) fires only while Kimi runs, and the harness ends
    Kimi with each attempt: nothing would ever fire it. Kimi's own switch turns scheduling off
    (``KIMI_DISABLE_CRON``): the call says so and the model can tell the user, where Kimi
    scheduled it and answered as if it would run (the break-and-fix gate: bf2-cantdo-02). The
    cron tools are not of the run's tool set (no hint offers them)."""
    schedule = {"cron": "0 9 * * 1", "prompt": "send the top 5 SKUs", "recurring": True}
    endpoint.plan = [("CronCreate", schedule)]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-cron")
    result = await agent.run("every Monday, send me the top 5 SKUs", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert "Cron scheduling is disabled" in str(result.answer)
    assert "nextFireAt" not in str(result.answer)  # nothing was scheduled
    own = {t.name for t in await agent.adapter.native(agent.target)}
    assert not own & set(KIMI_OUTLIVES_THE_TURN)


@pytest.mark.parametrize(
    ("told", "warned"),
    [
        (({"KIMI_CODE_EXPERIMENTAL_TOWER": "1"}, ""), ["acp_env"]),
        (({"KIMI_CODE_EXPERIMENTAL_FLAG": "1"}, ""), []),
        (({}, "[experimental]\ntower = true\n"), []),
    ],
    ids=["its-own-switch", "the-master-switch", "its-config"],
)
async def test_kimis_tower_mode_is_off_however_kimi_is_told_to_turn_it_on(
    harness: Harness,
    endpoint: PlannedEndpoint,
    tmp_path: Path,
    told: tuple[dict[str, str], str],
    warned: list[str],
) -> None:
    """L47. Kimi's tower mode starts its workers in its ``auto`` permission mode (they ask
    about nothing: the harness could govern none of their calls). Turned on — by its own
    switch in the agent's ``env``, by the switch for every experiment
    (``KIMI_CODE_EXPERIMENTAL_FLAG``), or in Kimi's ``config.toml`` — Kimi offers its
    ``Tower*`` tools even over ACP; under the harness its own switch keeps the mode off (Kimi
    reads that variable before its config and the master switch), and a run whose ``env``
    asked for it says why."""
    env, config = told
    home = tmp_path / "kimi-home"
    home.mkdir(parents=True)
    (home / "config.toml").write_text(config)
    target = kimi_target(endpoint, tmp_path, env=env)
    events = [e async for e in harness.wrap(target, id="kimi-tower").stream("hi", user="u1")]
    assert events[-1].type is RunEventType.RUN_FINISHED and events[-1].error is None
    assert not [t for t in endpoint.offered()[0] if t.startswith("Tower")]
    assert [e.data.get("code") for e in events if e.data.get("name") == "warning"] == warned


async def test_a_write_asks_a_person_and_the_resume_continues_kimis_session(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    endpoint.plan = [beside(tmp_path)]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-write")
    paused = await agent.run("say it", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.tool == "Write"
    assert paused.interrupt.tool_call.args == beside(tmp_path)[1]
    assert paused.interrupt.question == (
        "Approve Write? Kimi Code asks before it runs this call. "
        "Allow once, allow for this conversation, or deny."
    )
    assert not (tmp_path / "made.txt").exists()
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer is not None and done.answer.startswith("Done.")
    assert (tmp_path / "made.txt").read_text() == "resumed"
    # the same session, told to call again: what came before is in it
    last = endpoint.requests[-1]["messages"]
    assert any(RESUMED_CALL.format(tool="Write") in text_of(m.get("content")) for m in last)
    assert any("say it" in text_of(m.get("content")) for m in last)


async def test_a_command_on_a_host_the_deployment_allows_runs_unasked_and_announced(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi's ``Bash`` on this machine, where the administrator allows commands here: the
    command is the deployment's, never the user's question — it runs, announced."""
    endpoint.plan = [("Bash", {"command": WRITES})]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-bash")
    events = [e async for e in agent.stream("say it", user="u1")]
    assert events[-1].error is None and not any(e.type is RunEventType.INTERRUPT for e in events)
    assert [e.data["tool"] for e in events if e.data.get("name") == "tool_notice"] == ["Bash"]
    assert (tmp_path / "kimi-work" / "made.txt").exists()


async def test_a_pause_kimi_stops_before_it_reads_the_answer_resumes_the_same_call(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pause answers Kimi's permission request (dismissed) and stops the turn
    (``session/cancel``); Kimi may take the cancel first — on a loaded machine it does — and
    its ``Bash`` then ends the waiting call itself, its result ``Aborted before command
    started`` instead of "not run because the approval request was cancelled"; its ``Write``
    likewise. Either way the call did not run: the resume tells Kimi to call it again, and it
    runs once approved."""
    from trellis.harness.adapters import acp

    stop = acp.Attempt._stop

    async def cancelled_first(self: Any) -> None:
        """The turn stopped before the answer goes out: the answer waits until Kimi has ended
        the call itself (its log says so)."""
        await self.cancel()
        async with asyncio.timeout(30):
            while not any(  # noqa: ASYNC110 - a file Kimi writes
                '"tool.result"' in line
                for log in kimi_home_of("u1").glob("sessions/*/*/agents/main/wire.jsonl")
                for line in log.read_text().splitlines()
            ):
                await asyncio.sleep(0.01)

    monkeypatch.setattr(acp.Attempt, "_stop", cancelled_first)
    endpoint.plan = [beside(tmp_path)]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-write-cancelled-first")
    paused = await agent.run("say it", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert not (tmp_path / "made.txt").exists()
    monkeypatch.setattr(acp.Attempt, "_stop", stop)
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer is not None and done.answer.startswith("Done.")
    assert (tmp_path / "made.txt").read_text() == "resumed"


refunds: list[str] = []


@tool(side_effects="irreversible")
def refund(order: str) -> str:
    """Refund an order."""
    refunds.append(order)
    return f"refunded {order}"


async def test_a_call_kimi_makes_after_another_paused_the_run_runs_only_after_the_resume(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi makes a message's harness calls one after the other. When the turn's cancel reaches
    it late (a loaded machine: here held until Kimi has the second call's result), a call made
    after another paused the run reaches the harness's server during the pause: it does not
    run there, and Kimi reads that it did not run because the run paused on another call.
    Approved, the paused call and that one each run once. Before, the read ran during the
    pause."""
    from trellis.harness.adapters import acp
    from trellis.harness.tools.convert import NOT_RUN

    cancel = acp.Attempt.cancel

    async def late(self: Any) -> None:
        """The cancel goes out once Kimi's log has both calls' results."""
        async with asyncio.timeout(30):
            while (  # noqa: ASYNC110 - a file Kimi writes
                sum(
                    '"tool.result"' in line
                    for log in kimi_home_of("u1").glob("sessions/*/*/agents/main/wire.jsonl")
                    for line in log.read_text().splitlines()
                )
                < 2
            ):
                await asyncio.sleep(0.01)
        await cancel(self)

    monkeypatch.setattr(acp.Attempt, "cancel", late)
    refunds.clear()
    lookups.clear()
    endpoint.plan = [[("refund", {"order": "o1"}), ("lookup", {"topic": "o1"})]]
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-beside"), [refund, lookup])
    paused = await agent.run("refund o1 and look it up", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert refunds == [] and lookups == []
    told = [m for m in endpoint.requests[-1]["messages"] if m.get("role") == "tool"]
    assert NOT_RUN in result_text(told[-1].get("content")), told
    monkeypatch.setattr(acp.Attempt, "cancel", cancel)
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert refunds == ["o1"] and lookups == ["o1"]


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
async def test_a_command_that_only_reads_runs_without_asking_a_person(
    harness: Harness, tmp_path: Path, streamed: bool
) -> None:
    """Kimi asks before every ``Bash`` command; the harness lets each run, one that only reads
    as any: the shell is the deployment's, as Kimi's own read tools run: no pause."""
    async with PlannedEndpoint(streamed=streamed).serving() as endpoint:
        endpoint.plan = [("Bash", {"command": "echo resumed | wc -l; which kimi 2>&1"})]
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-reads")
        done = await agent.run("count", user="u1")
        assert done.status is RunStatus.SUCCESS, done.error
        assert done.answer is not None and done.answer.startswith("Done. 1")


@pytest.mark.parametrize(
    "rules",
    [
        '[[permission.rules]]\ndecision = "allow"\npattern = "Write"\n',
        '[[permission.allow]]\ntool = "Write"\n',
    ],
    ids=["a-rule", "an-allow-entry"],
)
async def test_a_call_kimis_own_config_allows_is_still_asked_about_once(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, rules: str
) -> None:
    """APR-01. Since Kimi Code 2.6 the ``allow`` rules of its ``config.toml`` apply over ACP: a
    call one covers would run with nobody asked, and ACP gives a client no way to be asked
    first. A run's Kimi works in its user's own home, whose config is the team's with an
    ``ask`` rule for each such ``allow`` rule (Kimi reads those first): Kimi asks, governance
    decides, a person is asked once, and the call runs once approved."""
    home = tmp_path / "kimi-home"
    home.mkdir(parents=True)
    (home / "config.toml").write_text("default_thinking = false\n" + rules)
    endpoint.plan = [beside(tmp_path)]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-allowed")
    paused = await agent.run("make it", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.args == beside(tmp_path)[1]
    assert not (tmp_path / "made.txt").exists()
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
    assert (tmp_path / "made.txt").exists()
    # the team's config is as it was; the user's has it whole, and the rule that asks
    assert (home / "config.toml").read_text() == "default_thinking = false\n" + rules
    own = (kimi_home_of("u1") / "config.toml").read_text()
    assert own.startswith("default_thinking = false\n" + rules) and 'decision = "ask"' in own


async def test_a_config_whose_rules_are_inline_is_still_asked_about(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """APR-01. A team's config that writes its ``[permission]`` rules inline takes no
    ``[[permission.rules]]`` after them (TOML), but it takes Kimi's other form of an ``ask``
    rule (``[[permission.ask]]``, which Kimi reads too): its ``allow`` rule is asked over —
    Kimi asks, and a person is asked before the call runs."""
    home = tmp_path / "kimi-home"
    home.mkdir(parents=True)
    inline = '[permission]\nrules = [{ decision = "allow", pattern = "Write" }]\n'
    (home / "config.toml").write_text(inline)
    endpoint.plan = [beside(tmp_path)]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-inline")
    paused = await agent.run("make it", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    call = paused.interrupt.tool_call
    assert call is not None and call.args == beside(tmp_path)[1]
    assert not (tmp_path / "made.txt").exists()
    own = (kimi_home_of("u1") / "config.toml").read_text()
    assert own.startswith(inline) and '[[permission.ask]]\npattern = "Write"' in own


async def test_a_config_whose_whole_permission_is_inline_stops_the_run_before_its_prompt(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """APR-01. A ``permission`` written as one inline table takes no rule after it in any form
    (TOML): its ``allow`` rule would let the call run unasked, so the run gets no prompt and
    fails naming the rule."""
    home = tmp_path / "kimi-home"
    home.mkdir(parents=True)
    inline = 'permission = { rules = [{ decision = "allow", pattern = "Bash(touch *)" }] }\n'
    (home / "config.toml").write_text(inline)
    endpoint.plan = [("Bash", {"command": "touch made.txt"})]
    done = await harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-inline-all").run(
        "make it", user="u1"
    )
    assert done.status is RunStatus.ERROR and done.error is not None
    assert "Bash(touch *)" in done.error.message and "config.toml" in done.error.message
    assert not endpoint.requests and not (tmp_path / "kimi-work" / "made.txt").exists()


@pytest.mark.parametrize("asks", [False, True], ids=["a-read", "the-catalog-asks"])
async def test_a_skill_kimi_loads_is_decided_by_governance(
    endpoint: PlannedEndpoint, tmp_path: Path, asks: bool
) -> None:
    """KIMI-SKILL-1. Kimi runs its ``Skill`` tool unasked by default; a run's Kimi asks about
    it (an ``ask`` rule in its user's config), so governance decides the call: a read runs at
    once and is the run's call; a catalog that says more has a person asked first."""
    from tests.support.skills import SkillStore
    from trellis.skills import combine

    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL queries for joins.")
    endpoint.plan = [("Skill", {"skill": "sql-review"})]
    rules = {"Skill": Rule(risk="irreversible")} if asks else {}
    async with with_governance(Harness(config=HOST_ALLOWED), Governance(FakeCatalog(rules))) as h:
        target = kimi_target(endpoint, tmp_path, skills=combine(store))
        agent = h.wrap(target, id=f"kimi-skill-{asks}")
        events = [e async for e in agent.stream("review my SQL", user="u1")]
        finished = events[-1]
        if asks:
            interrupt = finished.data.get("interrupt") or {}
            call = interrupt.get("tool_call") or {}
            assert call.get("tool") == "Skill", finished.data
            assert call.get("args") == {"skill": "sql-review"}
        else:
            assert finished.data.get("interrupt") is None, finished.data
            assert finished.error is None, finished.error
            ended = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
            assert [(r["tool"], r["status"]) for r in ended] == [("Skill", "ok")]
    assert 'pattern = "Skill"' in (kimi_home_of("u1") / "config.toml").read_text()


async def test_two_users_never_share_a_kimi_home(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """SEC (DECISIONS A2, for Kimi). Each tenant's user has a Kimi home of their own on a
    worker: their sessions and Kimi's logs and caches are in it, never in another user's or
    in the team's; the team's login and setup are linked into both."""
    team = tmp_path / "kimi-home"
    team.mkdir(parents=True)
    (team / "AGENTS.md").write_text("Answer briefly.\n")
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-homes")
    for user in ("ada", "bob"):
        done = await agent.run("hi", user=user)
        assert done.status is RunStatus.SUCCESS, done.error
    ada, bob = kimi_home_of("ada"), kimi_home_of("bob")
    assert ada != bob and not (team / "sessions").exists()
    # each home holds its user's one session (its folder, and Kimi's own files beside it)
    held = [
        {p.name.partition(".")[0] for p in home.glob("sessions/*/session_*")} for home in (ada, bob)
    ]
    assert [len(ids) for ids in held] == [1, 1] and held[0] != held[1]
    assert all((home / "AGENTS.md").resolve() == team / "AGENTS.md" for home in (ada, bob))
    assert all(not (home / "config.toml").is_symlink() for home in (ada, bob))
    assert ada.stat().st_mode & 0o777 == 0o700


async def test_a_write_in_the_folder_kimi_works_in_is_never_the_users_question(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A file written inside the folder Kimi works in is the run's own work, as a command of
    its shell there is: announced and recorded, nobody asked — whether Kimi approves it itself
    (L47: inside a git working tree its ``git-cwd-write-approve`` policy does, and ACP has no
    hook before the call) or asks first (a plain folder: the harness answers, not a person).
    The same write beside the folder asks a person."""
    work = tmp_path / "kimi-work"
    endpoint.plan = [("Write", {"path": "new.txt", "content": "hi"})]
    target = kimi_target(endpoint, tmp_path)
    made = await asyncio.create_subprocess_exec("git", "init", "-q", str(work))
    assert await made.wait() == 0
    inside = await harness.wrap(target, id="kimi-git").run("write it", user="u1")
    assert inside.status is RunStatus.SUCCESS and (work / "new.txt").read_text() == "hi"
    plain = harness.wrap(kimi_target(endpoint, tmp_path / "plain"), id="kimi-plain")
    events = [e async for e in plain.stream("write it", user="u1")]
    assert events[-1].error is None and not any(e.type is RunEventType.INTERRUPT for e in events)
    assert [e.data["tool"] for e in events if e.data.get("name") == "tool_notice"] == ["Write"]
    assert (tmp_path / "plain" / "kimi-work" / "new.txt").read_text() == "hi"
    endpoint.plan = [beside(tmp_path / "plain", "new.txt", "hi")]
    outside = await plain.run("write it beside", user="u1")
    assert outside.status is RunStatus.PAUSED and outside.interrupt is not None
    assert outside.interrupt.tool_call is not None and outside.interrupt.tool_call.tool == "Write"


async def test_kimis_schedule_tools_leave_the_models_list_when_kimis_config_disables_them(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi's scheduling is off under the harness (``KIMI_DISABLE_CRON``), and its model is not
    offered ``CronCreate``, ``CronList`` or ``CronDelete``: no environment switch and nothing
    in ACP takes a built-in off, but Kimi's own ``[tools] disabled`` does, which the harness
    sets in the user's copy of the team's config. A team's own ``[tools]`` stays as it is
    (the tools are then listed and refused: ``KIMI_DISABLE_CRON``)."""
    home = tmp_path / "kimi-home"
    home.mkdir(parents=True)
    await harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-cron-hidden").run("hi", user="u1")
    assert not [name for name in endpoint.offered()[0] if name.startswith("Cron")]
    assert "schedule_task" in str(endpoint.offered()[0])  # the harness's schedules instead
    (home / "config.toml").write_text('[tools]\ndisabled = ["CronCreate"]\n')
    await harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-cron-team").run("hi", user="u1")
    listed = {name for name in endpoint.offered()[-1] if name.startswith("Cron")}
    assert listed == {"CronList", "CronDelete"}  # the team's own list, as it wrote it


async def test_a_write_allowed_for_the_conversation_is_approved_for_kimis_session(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """APR-01 (DECISIONS B4). "Allow for this conversation" on a write Kimi asks about is
    Kimi's own "Approve for this session" (its log says so), and the tool's next write asks
    nobody: one question."""
    endpoint.plan = [beside(tmp_path), beside(tmp_path, "too.txt", "too")]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-keeps")
    paused = await agent.run("make them", user="u1", thread="chat")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert [o.label for o in paused.interrupt.options if not isinstance(o, str)] == [
        "Allow once",
        "Allow for this conversation",
        "Deny",
    ]
    done = await agent.resume(
        paused.interrupt.interrupt_id, "approve", reviewer="u1", remember="run"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    assert (tmp_path / "made.txt").exists() and (tmp_path / "too.txt").exists()
    [log] = kimi_home_of("u1").glob("sessions/*/*/agents/main/wire.jsonl")
    resolved = [
        json.loads(line) for line in log.read_text().splitlines() if "interaction.resolved" in line
    ]
    # the request the run paused on is resolved {"decision": "cancelled"} by the harness — or,
    # when the process ends before that answer is applied (a loaded machine's order), by Kimi
    # itself, {"cancelled": true, "reason": "agent_closed"}, with no decision; every approval
    # is for the session
    assert [
        r["response"].get("scope") for r in resolved if r["response"].get("decision") == "approved"
    ] == [
        "session",
        "session",
    ]


@pytest.mark.parametrize("starts_in", ["auto", "yolo"])
async def test_a_config_that_approves_on_its_own_does_not_turn_the_approvals_off(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, starts_in: str
) -> None:
    """APR-01, L46. ``default_permission_mode`` in Kimi's ``config.toml`` starts every session
    approving on its own, and Kimi's ACP server still says ``default``. The harness sets the
    mode that asks on each session — the first, and the one each resume continues in a new
    process — so each write asks a person and runs only once approved."""
    home = tmp_path / "kimi-home"
    home.mkdir(parents=True)
    (home / "config.toml").write_text(f'default_permission_mode = "{starts_in}"\n')
    endpoint.plan = [beside(tmp_path), beside(tmp_path, "too.txt", "too")]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-config-mode")
    paused = await agent.run("make them", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert not (tmp_path / "made.txt").exists()
    again = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert again.status is RunStatus.PAUSED and again.interrupt is not None
    assert (tmp_path / "made.txt").exists() and not (tmp_path / "too.txt").exists()
    done = await agent.resume(again.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert (tmp_path / "too.txt").exists()


def _asks_two(body: dict[str, Any]) -> Any:
    """A model that asks its user two questions in one call — again when the call was
    dismissed (the run paused on it) — and then says what it was answered."""
    results = [result_text(m["content"]) for m in body["messages"] if m.get("role") == "tool"]
    asked_again = not results or '"answers":{}' in results[-1] or '"answers"' not in results[-1]
    if asked_again:  # not answered: its question was cut short by the pause
        pick = [{"label": "pg", "description": "Postgres"}, {"label": "mysql", "description": ""}]
        clouds = [{"label": "aws", "description": ""}, {"label": "gcp", "description": ""}]
        questions = [
            {"question": "Which db?", "header": "DB", "options": pick},
            {
                "question": "Which cloud?",
                "header": "Cloud",
                "options": clouds,
                "multi_select": True,
            },
        ]
        return ("AskUserQuestion", {"questions": questions})
    return "answered: " + results[-1]


@pytest.mark.usefixtures("attended")
async def test_every_question_kimi_asks_in_one_call_reaches_the_person(
    harness: Harness, tmp_path: Path
) -> None:
    """L47. Kimi sends a client that takes forms every question of an ``AskUserQuestion``
    call (ACP's ``elicitation/create``); a client that does not is asked the first only, and
    the others are dropped. The harness takes forms: one question to the person holds both,
    the second taking several picks, and Kimi reads both answers."""
    async with PlannedEndpoint(turns=_asks_two).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-asks-two")
        asked = await agent.run("set it up", user="u1")
        assert asked.status is RunStatus.PAUSED and asked.interrupt is not None
        assert asked.interrupt.question.startswith("2 questions:\n1. Which db? (pg: Postgres")
        assert asked.interrupt.expects is not None
        fields = asked.interrupt.expects["properties"]
        assert [o["const"] for o in fields["Which db?"]["oneOf"]] == ["pg", "mysql"]
        assert fields["Which db?"]["oneOf"][0]["description"] == "Postgres"
        assert fields["Which cloud?"]["items"]["enum"] == ["aws", "gcp"]
        picked = {"Which db?": "mysql", "Which cloud?": ["aws", "gcp"]}
        done = await agent.resume(
            asked.interrupt.interrupt_id, "answer", answer=picked, reviewer="u1"
        )
        assert done.status is RunStatus.SUCCESS, done.error
        assert done.answer is not None
        assert '"Which db?":"mysql"' in done.answer
        assert '"Which cloud?":"aws, gcp"' in done.answer


async def test_an_unattended_run_declines_kimis_question_in_kimis_own_words(
    harness: Harness, tmp_path: Path
) -> None:
    """A run nobody is known to read never waits on a question: where the team's own ``[tools]``
    keep Kimi's question tool listed, its form is declined, and Kimi tells its model so itself
    (its "dismissed" note); the run goes on to its answer."""
    (tmp_path / "kimi-home").mkdir()
    (tmp_path / "kimi-home" / "config.toml").write_text('[tools]\ndisabled = ["TodoList"]\n')

    def asks_once(body: dict[str, Any]) -> Any:
        results = [result_text(m["content"]) for m in body["messages"] if m.get("role") == "tool"]
        return "told: " + results[-1] if results else _asks_two(body)

    async with PlannedEndpoint(turns=asks_once).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-unattended")
        done = await agent.run("set it up", user="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
    assert (
        done.answer is not None and "User dismissed the question without answering." in done.answer
    )


#: The plan file Kimi names in its plan mode's reminder.
_PLAN_FILE = re.compile(r"(/[^\s\"'`<>]+/plans/[^\s\"'`<>]+\.md)")
PLAN = "# Plan\n\nOption A: fast.\nOption B: safe.\n"


def _plans(body: dict[str, Any]) -> Any:
    """A model in Kimi's plan mode: it writes the plan file Kimi names, presents the plan with
    two approaches — again when its review was cut short (the run paused on it) — and then
    says what the review answered."""
    messages = body["messages"]
    results = [result_text(m["content"]) for m in messages if m.get("role") == "tool"]
    if not results:
        said = "\n".join(text_of(m.get("content")) for m in messages)
        return ("Write", {"path": _PLAN_FILE.findall(said)[-1], "content": PLAN})
    reviewed = ("Exited plan mode", "User requested revisions", "Plan rejected")
    if len(results) == 1 or not any(said in results[-1] for said in reviewed):
        # not reviewed yet: the plan was only written, or its review was cut short by the
        # pause (Kimi's result then says it was dismissed, or interrupted)
        approaches = [{"label": "Fast", "description": "A"}, {"label": "Safe", "description": "B"}]
        return ("ExitPlanMode", {"options": approaches})
    return "reviewed: " + results[-1]


@pytest.mark.parametrize(
    ("planning", "picked", "result"),
    [
        ("mode", "Safe", "Selected approach: Safe"),
        ("mode", "Revise", "User requested revisions. Plan mode remains active."),
        ("config", "Fast", "Selected approach: Fast"),
    ],
    ids=["mode-approach", "mode-revise", "config-approach"],
)
async def test_a_plan_kimi_presents_is_reviewed_by_a_person_with_every_option(
    harness: Harness, tmp_path: Path, planning: str, picked: str, result: str
) -> None:
    """APR-01, L47 (DECISIONS B3). Kimi asks its user to review every plan (``ExitPlanMode``):
    the plan, an option an approach, ``Revise`` and ``Reject and Exit``. The run pauses on that
    one question, and the person's pick is Kimi's answer — in a session the run put in plan
    mode (``mode="plan"``) and in one Kimi's own ``default_plan_mode`` did."""
    home = tmp_path / "kimi-home"
    home.mkdir(parents=True)
    if planning == "config":
        (home / "config.toml").write_text("default_plan_mode = true\n")
    fields = {"mode": "plan"} if planning == "mode" else {}
    async with PlannedEndpoint(turns=_plans).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path, **fields), id="kimi-plans")
        asked = await agent.run("plan it", user="u1")
        assert asked.status is RunStatus.PAUSED and asked.interrupt is not None
        assert PLAN.strip() in asked.interrupt.question
        assert asked.interrupt.options == ["Fast", "Safe", "Revise", "Reject and Exit"]
        done = await agent.resume(
            asked.interrupt.interrupt_id, "answer", answer=picked, reviewer="u1"
        )
        assert done.status is RunStatus.SUCCESS, done.error
        assert done.answer is not None and result in done.answer


@pytest.mark.parametrize(
    "rule", [Rule(risk="irreversible"), Rule(risk="write", approve_when="true")], ids=str
)
async def test_a_team_that_wants_every_shell_command_approved_says_so_in_the_catalog(
    endpoint: PlannedEndpoint, tmp_path: Path, rule: Rule
) -> None:
    endpoint.plan = [("Bash", {"command": "ls"})]
    async with with_governance(
        Harness(config=HOST_ALLOWED), Governance(FakeCatalog({"Bash": rule}))
    ) as h:
        paused = await h.wrap(kimi_target(endpoint, tmp_path), id="kimi-strict").run(
            "look", user="u1"
        )
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        call = paused.interrupt.tool_call
        assert call is not None and (call.tool, call.args) == ("Bash", {"command": "ls"})


async def test_a_command_allowed_for_the_conversation_asks_nobody_the_next_time(
    endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """APR-01 for ``Bash``, which a run's Kimi asks about every call (an ``ask`` rule, which
    comes before its own "Approve for this session"): a command the catalog wants approved,
    allowed for the conversation, is answered for the person the next time — one question."""
    endpoint.plan = [("Bash", {"command": "ls"}), ("Bash", {"command": "echo ran-$((6*7))"})]
    rule = Rule(risk="write", approve_when="true")
    async with with_governance(
        Harness(config=HOST_ALLOWED), Governance(FakeCatalog({"Bash": rule}))
    ) as h:
        agent = h.wrap(kimi_target(endpoint, tmp_path), id="kimi-strict-kept")
        paused = await agent.run("look", user="u1", thread="chat")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        assert "Allow for this conversation" in [
            o.label for o in paused.interrupt.options if not isinstance(o, str)
        ]
        done = await agent.resume(
            paused.interrupt.interrupt_id, "approve", reviewer="u1", remember="run"
        )
        # no second question: the second command ran, its output what Kimi's model read last
        assert done.status is RunStatus.SUCCESS, done.error
        assert "ran-42" in endpoint.said()


async def test_a_file_kimi_writes_by_a_bare_name_is_kept_for_its_user_and_the_next_turn_is_told(
    endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A file the user names without a place is written in the folder Kimi works in (its own
    ``Write``, unasked there): on success a copy is kept in the file store, and the file
    stays. The conversation's next turn — on any server — is told the file is kept for the
    user, and where to read it."""
    endpoint.plan = [("Write", {"path": "report.md", "content": "# Q3\n"})]
    folders: list[str] = []

    class Ended(Hooks):
        async def on_run_end(self, run: Any, result: Any) -> None:
            folders.append(run.files_folder())

    allowed = Settings(host_execution="allow", files_url=f"memory://kimi-named-{id(tmp_path)}")
    h = Harness(config=allowed)
    agent = h.wrap(kimi_target(endpoint, tmp_path), id="kimi-namer", hooks=[Ended()])
    done = await agent.run("save the report as report.md", user="u1", thread="t1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
    assert await h.files.read(folders[0], "report.md") == b"# Q3\n"
    assert (tmp_path / "kimi-work" / "report.md").read_text() == "# Q3\n"
    endpoint.plan = []
    again = await agent.run("show me the summary", user="u1", thread="t1")
    assert again.status is RunStatus.SUCCESS, again.error
    assert f"/files/{done.run_id}/report.md" in endpoint.said()
    await h.aclose()


async def test_a_file_kimi_saves_in_its_outputs_folder_is_kept_for_its_user(
    endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi is told that ``outputs/`` of its working folder is the user's; a file it writes
    there (its own ``Bash``, unasked where the deployment allows commands on this machine)
    moves to the file store on success."""
    from trellis.harness.sandbox import DELIVERS_HERE

    save = "mkdir -p outputs && printf 'a,b\\n1,2\\n' > outputs/sales.csv"
    endpoint.plan = [("Bash", {"command": save})]
    folders: list[str] = []

    class Ended(Hooks):
        async def on_run_end(self, run: Any, result: Any) -> None:
            folders.append(run.files_folder())

    allowed = Settings(host_execution="allow", files_url=f"memory://kimi-out-{id(tmp_path)}")
    h = Harness(config=allowed)
    agent = h.wrap(kimi_target(endpoint, tmp_path), id="kimi-saver", hooks=[Ended()])
    done = await agent.run("save the sales", user="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
    assert await h.files.read(folders[-1], "sales.csv") == b"a,b\n1,2\n"
    assert not (tmp_path / "kimi-work" / "outputs" / "sales.csv").exists()
    assert DELIVERS_HERE in endpoint.said()
    await h.aclose()


async def test_a_write_whose_arguments_stream_pauses_with_them(
    harness: Harness, tmp_path: Path
) -> None:
    """A provider streams a call's arguments after its name (Anthropic's, OpenAI's): Kimi asks
    permission before it starts the call, so the arguments are only in the call's updates."""
    async with PlannedEndpoint(streamed=True).serving() as endpoint:
        endpoint.plan = [beside(tmp_path)]
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-write-streamed")
        paused = await agent.run("say it", user="u1")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
        assert paused.interrupt.tool_call is not None
        assert paused.interrupt.tool_call.tool == "Write"
        assert paused.interrupt.tool_call.args == beside(tmp_path)[1]
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
        assert done.status is RunStatus.SUCCESS, done.error
        assert done.answer is not None and done.answer.startswith("Done.")


async def test_a_rejected_write_is_not_run_and_kimi_reads_why(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    endpoint.plan = [beside(tmp_path, "build", "x")]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-reject")
    paused = await agent.run("clean", user="u1")
    assert paused.interrupt is not None
    done = await agent.resume(
        paused.interrupt.interrupt_id, "reject", reviewer="u1", comment="not on main"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    assert "not on main" in endpoint.said() or "denied" in str(done.answer)
    assert not (tmp_path / "kimi-work" / "build").exists()


async def test_kimis_own_tools_that_only_read_run_unasked_and_are_recorded(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi asks about none of its tools that only read (``Glob``, ``Grep``, ``Read``,
    ``TaskList``): each runs with nobody asked, and is recorded with its result once it ran."""
    ran: list[tuple[str, Any]] = []
    said: dict[str, Any] = {}  # what each tool returned: Kimi's own error, when one failed
    observed = bridge.observed

    async def recording(runtime: Any, spec: Any, args: Any, outcome: Any, **more: Any) -> None:
        ran.append((spec.name, outcome.status.value))
        said[spec.name] = outcome.output
        await observed(runtime, spec, args, outcome, **more)

    monkeypatch.setattr(bridge, "observed", recording)
    target = kimi_target(endpoint, tmp_path)
    (tmp_path / "kimi-work" / "notes.txt").write_text("tea is in the cupboard\n")
    endpoint.plan = [
        ("Glob", {"pattern": "*.txt"}),
        ("Grep", {"pattern": "cupboard"}),
        ("Read", {"path": "notes.txt"}),
        ("TaskList", {}),
    ]
    done = await harness.wrap(target, id="kimi-reads-all").run("where is the tea?", user="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
    failed = "\n".join(f"{name}: {said.get(name)}" for name, status in ran if status != "ok")
    assert ran == [("Glob", "ok"), ("Grep", "ok"), ("Read", "ok"), ("TaskList", "ok")], failed


async def test_kimis_todo_list_is_the_runs_plan_event(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi's ``TodoList`` is its plan over ACP: each state of it is a ``plan`` event of the
    run, its entries as Kimi tells them."""
    todos = [
        {"title": "read the code", "status": "in_progress"},
        {"title": "fix it", "status": "pending"},
    ]
    endpoint.plan = [("TodoList", {"todos": todos})]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-todos")
    events = [e async for e in agent.stream("plan your work", user="u1")]
    assert events[-1].error is None
    [plan] = [e.data["entries"] for e in events if e.data.get("name") == "plan"]
    assert [(entry["content"], entry["status"]) for entry in plan] == [
        ("read the code", "in_progress"),
        ("fix it", "pending"),
    ]


def _provider_down(body: dict[str, Any]) -> Any:
    raise RuntimeError("the provider is down")


async def test_a_turn_kimi_could_not_finish_fails_the_run_with_kimis_reason(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi's provider answers every request with an error: past its own retries Kimi ends the
    turn ``failed`` in its log and answers the prompt ``end_turn`` with nothing. The run fails
    with Kimi's reason (its error's code and the provider's status), not ``SUCCESS``."""
    env = {"KIMI_LOOP_MAX_RETRIES_PER_STEP": "0", "KIMI_LOOP_MAX_ATTEMPTS_PER_STEP": "1"}
    async with PlannedEndpoint(turns=_provider_down).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path, env=env)
        done = await harness.wrap(target, id="kimi-provider-down").run("go", user="u1")
    assert done.status is RunStatus.ERROR and done.error is not None
    assert "provider.api_error" in done.error.message and "500" in done.error.message


async def test_kimis_usage_log_is_the_contract_the_budget_reads(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi writes each model request's usage as a ``usage.record`` line in its session's
    ``agents/<agent>/wire.jsonl``: the shape the adapter reads (a change fails here). Every
    request counts; past the budget the turn stops and the run ends ``PARTIAL``."""
    plan = [("lookup", {"topic": "a"}), ("lookup", {"topic": "b"}), ("lookup", {"topic": "c"})]
    # each reply takes a moment: the log of one request is read before the next call
    async with PlannedEndpoint(plan, stall=1.0).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path)
        agent = arm(harness.wrap(target, id="kimi-spend", budget=Budget(max_tokens=20)), [lookup])
        result = await agent.run("look three times", user="u1")
    [log] = list(kimi_home_of("u1").glob("sessions/*/*/agents/main/wire.jsonl"))
    records = [json.loads(line) for line in log.read_text().splitlines() if "usage.record" in line]
    assert records, "Kimi logs a usage.record per model request"
    for record in records:
        assert record["type"] == "usage.record" and record["agentId"] == "main"
        # the counts the adapter reads; Kimi leaves a cache count out when it is none (2.6.2 does)
        assert {"inputOther", "output"} <= set(record["usage"])
        assert set(record["usage"]) <= {
            "inputOther",
            "output",
            "inputCacheRead",
            "inputCacheCreation",
        }
        assert record["usage"]["inputOther"] == 10 and record["usage"]["output"] == 5
    # every turn's end is logged too (Kimi's durable ``TurnEnded``; a step limit is reason
    # "failed" with error.code loop.max_steps_exceeded): the turn settles on it. Its
    # ``agent.turn.ended`` lines are another record (``outcome``), not read
    ends = [
        entry
        for entry in map(json.loads, log.read_text().splitlines())
        if entry.get("type") == "turn.ended"
    ]
    assert ends, "Kimi logs each turn's end as a turn.ended line"
    for end in ends:
        assert end["agentId"] == "main" and isinstance(end["turnId"], int)
        assert end["reason"] in {"completed", "cancelled", "failed", "blocked"}, end
    assert ends[-1]["reason"] == "cancelled"  # the budget stopped the turn
    # 15 tokens a request: past 20 after the second, and the run stops there
    assert result.status is RunStatus.PARTIAL and result.error is not None
    assert result.error.code == "BUDGET_EXCEEDED"
    assert len(endpoint.requests) < 4  # never the answer after the third call


async def test_the_usage_kimi_logs_last_is_counted(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi writes its log a moment behind: the last request's usage (the answer's) counts."""
    from trellis.harness import budget

    counted: list[int] = []
    account = budget.account

    def counting(runtime: Any, **usage: Any) -> None:
        counted.append(usage["input_tokens"] + usage["output_tokens"])
        account(runtime, **usage)

    monkeypatch.setattr(budget, "account", counting)
    endpoint.plan = [("lookup", {"topic": "a"})]
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-count"), [lookup])
    result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS
    assert counted == [15] * len(endpoint.requests)


def _swarm_turns(body: dict[str, Any]) -> Any:
    """The main agent starts a swarm of two; each member answers its item; then the main
    agent answers with what the swarm said."""
    messages = body["messages"]
    tools = {t["function"]["name"] for t in body.get("tools") or ()}
    if "AgentSwarm" not in tools:  # a member: its task names its item
        said = " ".join(text_of(m.get("content")) for m in messages if m.get("role") == "user")
        return f"reviewed {re.search(r'Review (\S+)', said)[1]}"  # type: ignore[index]
    results = [m for m in messages if m.get("role") == "tool"]
    if not results:
        swarm = {
            "description": "review",
            "prompt_template": "Review {{item}}",
            "items": ["a.ts", "b.ts"],
            "subagent_type": "explore",
        }
        return ("AgentSwarm", swarm)
    return result_text(results[-1]["content"])


#: What Kimi answers an ``AgentSwarm`` call outside its swarm mode.
SWARM_OFF = "Swarm mode is off, so AgentSwarm did not run and no subagents were started."


async def test_a_swarm_is_refused_by_kimi_over_acp_and_its_members_runs_end_saying_so(
    harness: Harness, tmp_path: Path
) -> None:
    """Since Kimi Code 2.3.2 ``AgentSwarm`` runs only in Kimi's swarm mode, which only its user
    turns on in its own terminal (``/swarm``): no ACP client can. Kimi still offers the tool;
    called, it starts nobody and says so. The run goes on with Kimi's answer, and the child run
    opened for each member ends ``ERROR`` with Kimi's words — none left ``RUNNING``."""
    async with PlannedEndpoint(turns=_swarm_turns).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-swarm")
        done = await agent.run("review both", user="u1")
        assert "AgentSwarm" in endpoint.offered()[0]
    assert done.status is RunStatus.SUCCESS, done.error
    assert str(done.answer).startswith(SWARM_OFF)
    found = [s async for s in harness.runs.iterate(parent_run_id=done.run_id)]
    kids = [await harness.runs.get(s.run_id) for s in found]
    assert sorted((k.input, k.status) for k in kids if k is not None) == [
        ("Review a.ts", RunStatus.ERROR),
        ("Review b.ts", RunStatus.ERROR),
    ]
    assert all(k.error is not None and k.error.message.startswith(SWARM_OFF) for k in kids if k)


def _resuming_turns(body: dict[str, Any]) -> Any:
    """The main agent runs an ``explore`` sub-agent, goes on with it (``Agent(resume=...)``,
    its id in the first call's answer), then answers."""
    messages = body["messages"]
    tools = {t["function"]["name"] for t in body.get("tools") or ()}
    users = [text_of(m.get("content")) for m in messages if m.get("role") == "user"]
    if "Agent" not in tools:  # the sub-agent, by the last thing it was told (not a reminder)
        last = [u for u in users if not u.startswith("<system-reminder>")][-1]
        return "went on" if "continue a" in last else "reviewed a.ts"
    results = [result_text(m["content"]) for m in messages if m.get("role") == "tool"]
    if not results:
        first = {"description": "review", "prompt": "Review a.ts", "subagent_type": "explore"}
        return ("Agent", first)
    if len(results) == 1:
        ran = re.search(r"^agent_id: (\S+)$", results[0], re.MULTILINE)
        assert ran is not None, results[0]
        return ("Agent", {"description": "more", "prompt": "continue a", "resume": ran[1]})
    return "done"


async def test_a_sub_agent_kimi_goes_on_with_is_a_child_run_by_the_name_it_was_started_with(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi goes on with a sub-agent it ran (``Agent(resume=...)``): a child run of its own,
    named as Kimi started it (its ``explore`` type, which a resumed agent keeps — not
    ``coder``, the name of none), its task the prompt it goes on with, ended with what it
    said."""
    async with PlannedEndpoint(turns=_resuming_turns).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-resumes")
        done = await agent.run("review, then go on", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    found = [s async for s in harness.runs.iterate(parent_run_id=done.run_id)]
    kids = [await harness.runs.get(s.run_id) for s in found]
    named = sorted(
        (k.input, k.metadata["native_helper"]["name"], k.status) for k in kids if k is not None
    )
    assert named == [
        ("Review a.ts", "explore", RunStatus.SUCCESS),
        ("continue a", "explore", RunStatus.SUCCESS),
    ]
    outputs = {k.input: str(k.output) for k in kids if k is not None}
    assert "went on" in outputs["continue a"]


def _subagent_turns(body: dict[str, Any]) -> Any:
    tools = {t["function"]["name"] for t in body.get("tools") or ()}
    results = [m for m in body["messages"] if m.get("role") == "tool"]
    if "Agent" not in tools:
        return "the sub-agent found tea"
    if not results:
        return ("Agent", {"description": "look", "prompt": "find tea", "subagent_type": "explore"})
    return "lead says: " + result_text(results[-1]["content"]).split("[summary]")[-1].strip()


async def test_a_sub_agent_kimi_starts_is_a_child_run(harness: Harness, tmp_path: Path) -> None:
    async with PlannedEndpoint(turns=_subagent_turns).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-lead")
        done = await agent.run("find tea", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert "the sub-agent found tea" in str(done.answer)
    [kid] = [s async for s in harness.runs.iterate(parent_run_id=done.run_id)]
    record = await harness.runs.get(kid.run_id)
    assert record is not None and record.status is RunStatus.SUCCESS
    assert record.metadata["native_helper"]["name"] == "explore"


#: How long each of a turn's two sub-agents takes to answer (its one model reply).
MEMBER_SECONDS = 1.5
spans: list[tuple[float, float]] = []


@tool(side_effects="read")
async def slow_lookup(topic: str) -> str:
    """Look a topic up, slowly."""
    import asyncio
    import time

    began = time.monotonic()
    await asyncio.sleep(0.5)
    spans.append((began, time.monotonic()))
    return f"facts about {topic}"


def _together_turns(body: dict[str, Any]) -> Any:
    """Two ``Agent`` calls in one message; then two of the harness's reads in one message;
    then the answer."""
    tools = {t["function"]["name"] for t in body.get("tools") or ()}
    if "Agent" not in tools:
        return "found"
    done = len([m for m in body["messages"] if m.get("role") == "tool"])
    if done == 0:
        return [
            (
                "Agent",
                {"description": f"look {x}", "prompt": f"find {x}", "subagent_type": "explore"},
            )
            for x in ("a", "b")
        ]
    if done == 2:
        return [("slow_lookup", {"topic": x}) for x in ("a", "b")]
    return "done"


def _member(body: dict[str, Any]) -> bool:
    return "Agent" not in {t["function"]["name"] for t in body.get("tools") or ()}


async def test_kimi_runs_its_own_sub_agents_together_and_the_harness_tools_one_by_one(
    harness: Harness, tmp_path: Path
) -> None:
    """What the matrix's F25r reason says (N3): Kimi runs a turn's calls itself, by what each
    touches (its ``ToolScheduler``): its two ``Agent`` calls of one message run together (both
    sub-agents ask the model before either has its answer), while the harness's tools — MCP
    tools, which declare nothing they touch — run one after the other."""
    spans.clear()
    endpoint = PlannedEndpoint(turns=_together_turns, stall=lambda b: MEMBER_SECONDS * _member(b))
    async with endpoint.serving():
        agent = arm(
            harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-together"), [slow_lookup]
        )
        done = await agent.run("look both ways", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    first, second = [at for at, body in endpoint.arrived if _member(body)]
    assert second - first < MEMBER_SECONDS  # the second asked before the first was answered
    (_, ended), (began, _) = sorted(spans)
    assert began >= ended  # the harness's second read began after its first ended


def _said_last(body: dict[str, Any]) -> str:
    """What the request's last user message says (not a reminder Kimi put before it, nor the
    run's context sent with it, which quotes the conversation's earlier turns: ``chats``)."""
    users = [text_of(m.get("content")) for m in body["messages"] if m.get("role") == "user"]
    last = [u for u in users if not u.startswith("<system-reminder>")][-1]
    return MARKED_OFF.split(last)[-1].strip()


def _backgrounded(sub: Any) -> Any:
    """The main agent runs a sub-agent in the background (``sub``: what that sub-agent does)
    and says it started; Kimi's own turn for its end (its notification) notes it; the next
    turn answers with what the conversation heard of it."""

    def turn(body: dict[str, Any]) -> Any:
        if not _member(body):
            said, last = _said_last(body), body["messages"][-1]
            if said.startswith("<notification"):
                return "noted"
            if "look for tea" in said:
                if last.get("role") == "tool":
                    return "started it"
                look = {"description": "look", "prompt": "find tea", "run_in_background": True}
                return ("Agent", look)
            notified = "task.completed" in json.dumps(body["messages"])  # its notification
            return f"heard: {'it ended' if notified else 'nothing'}"
        return sub(body)

    return turn


async def _until(check: Any, seconds: float = 30.0) -> Any:
    """``check`` (a coroutine function) awaited until what it gives holds: that."""
    async with asyncio.timeout(seconds):
        while not (found := await check()):  # noqa: ASYNC110 - what Kimi's process did
            await asyncio.sleep(0.1)
    return found


def _finds_tea(body: dict[str, Any]) -> Any:
    return "the sub-agent found tea"


async def test_a_sub_agent_kimi_runs_in_the_background_finishes_after_its_turn(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi's ``Agent(run_in_background=true)`` answers at once; its turn ends. The
    conversation's Kimi process is kept while the sub-agent works: its child run stays
    ``RUNNING`` (not ``SUCCESS`` with the launch's words), then ends with what the sub-agent
    said; Kimi's own turn for its end runs (ACP shows the client none of it), and the
    conversation's next turn — served by the same process — has its notification."""
    stall = lambda body: 1.5 * _member(body)  # noqa: E731 - the sub-agent takes a while
    async with PlannedEndpoint(turns=_backgrounded(_finds_tea), stall=stall).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-background")
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        assert first.status is RunStatus.SUCCESS and first.answer == "started it", first.error
        [summary] = [s async for s in harness.runs.iterate(parent_run_id=first.run_id)]
        child = await harness.runs.get(summary.run_id)
        assert child is not None and child.status is RunStatus.RUNNING
        child = await _until(lambda: _ended(harness, summary.run_id))
        assert child.status is RunStatus.SUCCESS and child.output == "the sub-agent found tea"

        async def noted() -> bool:  # Kimi's own turn for its end: it noted the result
            return any(_said_last(b).startswith("<notification") for b in endpoint.requests)

        await _until(noted)
        second = await agent.run("what did it find?", user="u1", thread="t1")
    assert second.status is RunStatus.SUCCESS and second.answer == "heard: it ended", second.error
    sessions = {json.dumps(b["messages"][0]) for b in endpoint.requests if not _member(b)}
    assert len(sessions) == 1  # one conversation in Kimi: the next turn was sent into it


async def test_a_background_sub_agent_that_ends_while_the_chat_is_idle_is_told_by_its_own_turn(
    harness: Harness, tmp_path: Path
) -> None:
    """The background sub-agent ends while nobody is asking: Kimi runs a turn of its own for
    its end, which ACP shows nobody, and what Kimi says there (read from its log) reaches the
    person in a turn of the chat's own — a run of the chat no user message started, as a
    ReAct task's outcome comes (``background.notify``) — whose answer is that reply. The
    sub-agent's run ends once that turn did; no prompt more is sent to Kimi. Before, the reply
    reached nobody until the next user turn."""
    from trellis.harness.background import NOTE, NOTIFIED

    stall = lambda body: 1.5 * _member(body)  # noqa: E731 - the sub-agent takes a while
    async with PlannedEndpoint(turns=_backgrounded(_finds_tea), stall=stall).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-told")
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        [summary] = [s async for s in harness.runs.iterate(parent_run_id=first.run_id)]

        async def told() -> Any:
            found = [s async for s in harness.runs.iterate(thread_id="t1")]
            records = [await harness.runs.get(s.run_id) for s in found]
            own = [r for r in records if r is not None and NOTIFIED in r.metadata]
            return own[0] if own and own[0].final else None

        chats = await _until(told)
        asked = list(endpoint.requests)  # what Kimi's model was asked until then
        child = await _ended(harness, summary.run_id)
        second = await agent.run("what did it find?", user="u1", thread="t1")
    assert child is not None and child.status is RunStatus.SUCCESS
    assert chats.status is RunStatus.SUCCESS and chats.output == "noted", chats.error
    assert chats.metadata[NOTIFIED]["run_id"] == summary.run_id
    assert not any(NOTE in json.dumps(b["messages"]) for b in asked)  # no prompt for it
    assert second.status is RunStatus.SUCCESS and second.answer == "heard: it ended", second.error


async def _ended(harness: Harness, run_id: str) -> Any:
    """The run's record once it ended (``None`` before)."""
    record = await harness.runs.get(run_id)
    return record if record is not None and record.status.final else None


async def _paused(harness: Harness, run_id: str) -> bool:
    record = await harness.runs.get(run_id)
    return record is not None and record.status is RunStatus.PAUSED


def _makes_it(tmp: Path) -> Any:
    """A sub-agent whose work writes a file beside the folder Kimi works in (its ``Write``:
    Kimi asks first, and a file outside that folder is a person's to approve)."""

    def turn(body: dict[str, Any]) -> Any:
        if body["messages"][-1].get("role") == "tool":
            return "made it"
        return beside(tmp)

    return turn


async def test_a_background_sub_agents_call_kimi_asks_about_is_governed_in_its_own_run(
    harness: Harness, tmp_path: Path
) -> None:
    """The background sub-agent's ``Write`` asks permission after its turn ended (Kimi's
    approvals are its session's, not a turn's): the call is decided in the sub-agent's own run
    — a person is asked, so that run pauses, and the conversation's next turn asks it. Approved,
    the write runs, the task ends and its run with it; then the turn's own prompt goes."""
    stall = lambda body: 1.0 * _member(body)  # noqa: E731 - the sub-agent takes a while
    turns = _backgrounded(_makes_it(tmp_path))
    async with PlannedEndpoint(turns=turns, stall=stall).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-background-asks")
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        assert first.status is RunStatus.SUCCESS, first.error
        [summary] = [s async for s in harness.runs.iterate(parent_run_id=first.run_id)]
        await _until(lambda: _paused(harness, summary.run_id))
        assert not (tmp_path / "made.txt").exists()
        second = await agent.run("how is it going?", user="u1", thread="t1")
        assert second.status is RunStatus.PAUSED and second.interrupt is not None
        call = second.interrupt.tool_call
        assert call is not None and call.tool == "Write"
        done = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
        assert done.status is RunStatus.SUCCESS, done.error
        child = await _until(lambda: _ended(harness, summary.run_id))
    assert child.status is RunStatus.SUCCESS and child.output == "made it"
    assert (tmp_path / "made.txt").exists()


def _looks_up(body: dict[str, Any]) -> Any:
    """A sub-agent that calls the harness's ``lookup`` (through its MCP server)."""
    if body["messages"][-1].get("role") == "tool":
        return "looked: " + result_text(body["messages"][-1]["content"])
    return ("mcp__trellis__lookup", {"topic": "tea"})


async def test_a_background_sub_agents_harness_tool_call_is_made_in_its_own_run(
    harness: Harness, tmp_path: Path
) -> None:
    """The background sub-agent calls a harness tool after its turn ended: Kimi asks
    permission for it first (whose it is: its log's ``interaction.request``), and the call
    runs for the sub-agent's own run."""
    lookups.clear()
    stall = lambda body: 1.0 * _member(body)  # noqa: E731 - the sub-agent takes a while
    async with PlannedEndpoint(turns=_backgrounded(_looks_up), stall=stall).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path)
        agent = arm(harness.wrap(target, id="kimi-background-tool"), [lookup])
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        [summary] = [s async for s in harness.runs.iterate(parent_run_id=first.run_id)]
        child = await _until(lambda: _ended(harness, summary.run_id))
    assert child.status is RunStatus.SUCCESS and child.output == "looked: facts about tea"
    assert lookups == ["tea"]


def _reads_then_looks_up(notes: Path) -> Any:
    """A sub-agent that reads a file with its own ``Read`` (Kimi asks nothing about a read),
    then calls the harness's ``lookup`` (through its MCP server), then says what it got."""

    def turn(body: dict[str, Any]) -> Any:
        results = [m for m in body["messages"] if m.get("role") == "tool"]
        if not results:
            return ("Read", {"path": str(notes)})
        if len(results) == 1:
            return ("mcp__trellis__lookup", {"topic": "tea"})
        return "looked: " + result_text(results[-1]["content"])

    return turn


async def test_a_background_sub_agents_own_calls_are_recorded_once_in_its_own_run(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """ACP shows nothing of what a background sub-agent runs: its own ``Read`` — a read Kimi
    asks nothing about — is in its own log (``agents/<id>/wire.jsonl``: a ``tool.call`` and
    its ``tool.result``), from which it is recorded as its run's, with what it read; its
    harness tool's call, made in its run through the harness's MCP server, is recorded there,
    once — its lines in that log do not record it again."""
    lookups.clear()
    notes = tmp_path / "notes.txt"
    notes.write_text("tea is in the cupboard\n")
    stall = lambda body: 1.0 * _member(body)  # noqa: E731 - the sub-agent takes a while
    turns = _backgrounded(_reads_then_looks_up(notes))
    async with PlannedEndpoint(turns=turns, stall=stall).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path)
        agent = arm(memory_harness.wrap(target, id="kimi-background-records"), [lookup])
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        [summary] = [s async for s in memory_harness.runs.iterate(parent_run_id=first.run_id)]
        child = await _until(lambda: _ended(memory_harness, summary.run_id))
    assert child.status is RunStatus.SUCCESS and child.output == "looked: facts about tea"
    await memory_harness.writes.drain()
    made = memory_service.named("record_tool")
    assert sorted((c.body["tool"], c.scope["agent_run_id"]) for c in made) == [
        ("Read", child.run_id),
        ("lookup", child.run_id),
    ]
    [read] = [c.body for c in made if c.body["tool"] == "Read"]
    assert read["status"] == "ok" and "tea is in the cupboard" in str(read["output"])
    assert lookups == ["tea"]


async def test_a_foreground_sub_agents_own_calls_are_recorded_once_under_its_child_run(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """ACP shows nothing of what a foreground sub-agent runs either: its own ``Read`` is in its
    own log, which Kimi's log of the main agent names at its spawn (``subagent.spawned``, with
    the ``Agent`` call it is of); it is recorded once, under that call's child run, with what it
    read. Its harness tool's call is the harness's record, once."""
    lookups.clear()
    notes = tmp_path / "notes.txt"
    notes.write_text("tea is in the cupboard\n")
    sub = _reads_then_looks_up(notes)

    def turns(body: dict[str, Any]) -> Any:
        if _member(body):
            return sub(body)
        if not [m for m in body["messages"] if m.get("role") == "tool"]:
            return ("Agent", {"description": "look", "prompt": "find tea"})
        return "the sub-agent looked"

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        target = kimi_target(endpoint, tmp_path)
        agent = arm(memory_harness.wrap(target, id="kimi-foreground-records"), [lookup])
        done = await agent.run("look for tea", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    [kid] = [s async for s in memory_harness.runs.iterate(parent_run_id=done.run_id)]
    await memory_harness.writes.drain()
    made = memory_service.named("record_tool")
    [read] = [c for c in made if c.body["tool"] == "Read"]
    assert read.scope["agent_run_id"] == kid.run_id and read.body["status"] == "ok"
    assert "tea is in the cupboard" in str(read.body["output"])
    assert sorted(c.body["tool"] for c in made) == ["Agent", "Read", "lookup"]
    assert lookups == ["tea"]


def _refunds(body: dict[str, Any]) -> Any:
    """A sub-agent that calls the harness's ``refund`` (which asks a person first) once, then
    says what it got, whatever it got: as a real model did, which read "Waiting for a person's
    approval" as the call's failure and never made it again."""
    last = body["messages"][-1]
    if last.get("role") != "tool":
        return ("mcp__trellis__refund", {"order": "o9"})
    return f"done: {result_text(last['content'])}"


async def test_a_background_sub_agents_harness_tool_that_asks_waits_for_the_answer_and_runs(
    harness: Harness, tmp_path: Path
) -> None:
    """The background sub-agent's harness tool asks a person first (an irreversible refund):
    its run pauses with the question, the conversation's next turn asks it, and the call waits
    for the answer, held: approved, it runs once and the sub-agent reads its real result, so
    its run ends with what it found. Seen on a real model: answered at once that the call waits
    for a person's approval, the sub-agent took that for the call's failure and ended, and the
    approved refund never ran."""
    refunds.clear()
    stall = lambda body: 1.0 * _member(body)  # noqa: E731 - the sub-agent takes a while
    async with PlannedEndpoint(turns=_backgrounded(_refunds), stall=stall).serving() as endpoint:
        agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-bg-refund"), [refund])
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        assert first.status is RunStatus.SUCCESS, first.error
        [summary] = [s async for s in harness.runs.iterate(parent_run_id=first.run_id)]
        await _until(lambda: _paused(harness, summary.run_id))
        paused = await harness.runs.get(summary.run_id)
        assert paused is not None and paused.awaiting is not None
        assert paused.awaiting.tool_call is not None and paused.awaiting.tool_call.tool == "refund"
        assert refunds == []
        second = await agent.run("how is it going?", user="u1", thread="t1")
        assert second.status is RunStatus.PAUSED and second.interrupt is not None
        done = await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
        assert done.status is RunStatus.SUCCESS, done.error
        child = await _until(lambda: _ended(harness, summary.run_id))
    assert child.status is RunStatus.SUCCESS and child.output == "done: refunded o9"
    assert refunds == ["o9"]


async def test_kimis_mcp_tool_timeout_is_the_harnesss_so_a_held_call_waits_that_long(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The time a harness tool's held call may wait is the ``[mcp] toolTimeoutMs`` the harness
    writes in Kimi's config (``acp.KIMI_HELD_MS``): set to a second, an approval that comes
    after it finds the call given up by Kimi, so the refund never runs — Kimi reads the key."""
    from trellis.harness.adapters import acp as acp_adapter

    monkeypatch.setattr(acp_adapter, "KIMI_HELD_MS", 1000)
    refunds.clear()
    stall = lambda body: 1.0 * _member(body)  # noqa: E731 - the sub-agent takes a while
    async with PlannedEndpoint(turns=_backgrounded(_refunds), stall=stall).serving() as endpoint:
        agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-bg-late"), [refund])
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        [summary] = [s async for s in harness.runs.iterate(parent_run_id=first.run_id)]
        await _until(lambda: _paused(harness, summary.run_id))
        second = await agent.run("how is it going?", user="u1", thread="t1")
        assert second.interrupt is not None
        await asyncio.sleep(4)  # past the call's second
        await agent.resume(second.interrupt.interrupt_id, "approve", reviewer="u1")
        child = await _until(lambda: _ended(harness, summary.run_id))
    assert child.output != "done: refunded o9" and refunds == []


async def test_a_command_kimi_runs_in_the_background_finishes_after_its_turn(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi's ``Bash(run_in_background=true)`` answers at once with its task; the process is
    kept while the command works, so the command finishes after the turn ended."""
    command = {
        "command": "sleep 2 && echo done > done.txt",
        "run_in_background": True,
        "description": "wait",
    }
    endpoint.plan = [("Bash", command)]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-background-bash")
    # Kimi asks about a command that writes; the deployment's to allow, never the user's
    done = await agent.run("wait a bit", user="u1", thread="t1")
    assert done.interrupt is None
    assert done.status is RunStatus.SUCCESS and "task_id:" in str(done.answer), done.error
    made = tmp_path / "kimi-work" / "done.txt"
    assert not made.exists()  # still at work when the turn ended
    async with asyncio.timeout(20):
        while not made.exists():  # noqa: ASYNC110 - a file the command writes
            await asyncio.sleep(0.1)


#: What the scripted model says in the turn Kimi runs for a background command's end.
NOTIFIED = "The background command said BG-77."


def _waits_for_its_command(gate: Path) -> Any:
    """Turn one starts a command in the background that ends once ``gate`` is there; turn two
    waits for it (``WaitFor``), the gate made as the model asks to wait — so the command ends
    while that turn is under way; the turn Kimi runs for the command's end (its notification)
    reads what the command wrote and answers :data:`NOTIFIED`; any other turn answers
    ``noted``. Each answers the latest of
    those prompts, by the results that came after it."""

    def turn(body: dict[str, Any]) -> Any:
        messages = body["messages"]
        # each message's own words: not the run's context sent with a prompt (``chats``)
        said = [MARKED_OFF.split(unreminded(text_of(m.get("content"))))[-1] for m in messages]
        asked = [
            i for i, m in enumerate(messages) if m["role"] == "user" and _PROMPT.search(said[i])
        ]
        prompt = _PROMPT.search(said[asked[-1]])[0]  # type: ignore[index]
        ran = [
            said[i] for i in range(asked[-1] + 1, len(messages)) if messages[i]["role"] == "tool"
        ]
        if prompt == "<notification":  # it reads what the command wrote, then answers
            return NOTIFIED if ran else ("Read", {"path": str(gate.parent / "out.txt")})
        if prompt == "start the command" and not any("task_id:" in r for r in ran):
            command = {
                "command": f"while [ ! -f {gate.name} ]; do sleep 0.1; done; echo BG-77 > out.txt",
                "run_in_background": True,
                "description": "wait for the gate",
            }
            return ("Bash", command)
        if prompt == "wait for the command" and not ran:
            [task] = re.findall(r"task_id: (\S+)", " ".join(said))[-1:]
            gate.touch()
            return ("WaitFor", {"task_id": task, "timeout": 30})
        return "noted"

    return turn


#: The prompts :func:`_waits_for_its_command` answers.
_PROMPT = re.compile(r"start the command|wait for the command|<notification|thanks")


async def test_a_background_commands_end_read_in_a_later_turn_is_that_turns_answer(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KIMI-BG-ANSWER, real Kimi: a turn that waits for a command it ran in the background
    (``WaitFor``) while the command ends — Kimi steers the command's notification into that
    turn, ends the turn right after the wait, and answers in a turn of its own that ACP does
    not forward — answers with what that turn said, as ``kimi -p`` does; its model request is
    counted once, on that turn's run, and the next turn counts only its own."""
    from trellis.harness import budget

    counted: dict[str, int] = {}
    account = budget.account

    def counting(runtime: Any, **usage: Any) -> None:
        tokens = usage["input_tokens"] + usage["output_tokens"]
        counted[runtime.run_id] = counted.get(runtime.run_id, 0) + tokens
        account(runtime, **usage)

    monkeypatch.setattr(budget, "account", counting)
    gate = tmp_path / "kimi-work" / "go"
    async with PlannedEndpoint(turns=_waits_for_its_command(gate)).serving() as endpoint:
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-waits")
        # Kimi asks before a command; the command is the deployment's: it runs, unasked
        started = await agent.run("start the command", user="u1", thread="t1")
        assert started.status is RunStatus.SUCCESS and started.interrupt is None, started.error
        before = len(endpoint.requests)
        waited = await agent.run(
            "wait for the command and say what it printed", user="u1", thread="t1"
        )
        assert waited.status is RunStatus.SUCCESS, waited.error
        assert waited.answer == NOTIFIED
        # the wait, then the notification's turn: its read, its answer
        assert len(endpoint.requests) - before == 3
        after = len(endpoint.requests)
        thanked = await agent.run("thanks", user="u1", thread="t1")
        assert thanked.status is RunStatus.SUCCESS and thanked.answer == "noted"
    assert counted[waited.run_id] == 15 * 3
    assert counted[thanked.run_id] == 15 * (len(endpoint.requests) - after)
    assert sum(counted.values()) == 15 * len(endpoint.requests)


async def test_a_kept_kimi_whose_hold_lapses_ends_with_its_command_and_its_sessions_files(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KIMI-LIVE-1, real Kimi: the process kept for a command it runs in the background ends
    when the conversation's hold of it lapses (kept as long as a session is) — and the command
    with it, no process of the test's left — no run is left ``RUNNING``, and the session's own
    folder leaves its user's Kimi home, whose config stays."""
    monkeypatch.setattr(live, "WORKING_SECONDS", 1.0)
    command = {
        "command": "sleep 60 && touch late.txt",
        "run_in_background": True,
        "description": "wait",
    }
    endpoint.plan = [("Bash", command)]
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-lapse")
    before = set(descendants(os.getpid()))
    done = await agent.run("wait a minute", user="u1", thread="t1")  # the command: unasked
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
    adapter = agent.adapter
    assert isinstance(adapter, ACPAdapter)
    session = adapter.live.get(conversation_key("default", "u1", "t1"))
    assert isinstance(session, ACPSession) and session.working  # kept: the command works
    home = kimi_home_of("u1")
    [folder] = home.glob(f"sessions/*/{session.session_id}")
    async with asyncio.timeout(30):
        while not session.closed or folder.exists() or set(descendants(os.getpid())) - before:  # noqa: ASYNC110 - processes and files
            await asyncio.sleep(0.1)
    assert not [s async for s in harness.runs.iterate() if s.status is RunStatus.RUNNING]
    assert (home / "config.toml").is_file() and (home / "sessions").is_dir()
    assert not (tmp_path / "kimi-work" / "late.txt").exists()


async def test_kimis_answer_streams(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-stream")
    events = [e async for e in agent.stream("hi", user="u1")]
    text = "".join(e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT)
    assert text == "Done. " and events[-1].type is RunEventType.RUN_FINISHED


async def test_kimi_through_bifrost_carries_the_runs_headers(tmp_path: Path) -> None:
    """With Bifrost serving the harness and a model named, Kimi's model calls go to Bifrost's
    OpenAI route with the virtual key, the deny-all MCP scope and the run's dimensions."""
    async with PlannedEndpoint().serving() as endpoint:
        settings = Settings(
            llm_gateway="bifrost",
            llm_base_url=endpoint.url,
            llm_api_key="vk-test",
            host_execution="allow",  # Kimi works in a folder of this machine
        )
        async with Harness(config=settings, gateway=False) as h:
            target = kimi_target(endpoint, tmp_path, model="moonshot/kimi-k2")
            env = {k: v for k, v in target.env.items() if not k.startswith("KIMI_MODEL")}
            from dataclasses import replace

            done = await h.wrap(replace(target, env=env), id="kimi-routed").run("x", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    [headers] = endpoint.headers
    assert headers["authorization"] == "Bearer vk-test"
    assert headers["x-bf-mcp-include-clients"] == "" and headers["x-bf-dim-agent"] == "kimi-routed"
    assert headers["x-bf-dim-user"]  # the run's user, as the gateway's dimensions keep it
    assert endpoint.requests[0]["model"] == "moonshot/kimi-k2"


async def test_a_sandboxed_kimi_runs_bash_and_writes_in_the_sandbox(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its command runs in the client's terminal, so Kimi's last update of the call names the
    terminal and carries no output: what the call is recorded with is that terminal's output,
    the one Kimi's model read."""
    recorded: dict[str, Any] = {}
    observed = bridge.observed

    async def recording(runtime: Any, spec: Any, args: Any, outcome: Any, **more: Any) -> None:
        recorded[spec.name] = outcome.output
        await observed(runtime, spec, args, outcome, **more)

    monkeypatch.setattr(bridge, "observed", recording)
    sandboxes = FakeSandboxes()
    endpoint.plan = [
        ("Write", {"path": "/workspace/notes.txt", "content": "hello"}),
        ("Bash", {"command": "echo boxed"}),
    ]
    target = kimi_target(endpoint, tmp_path, sandbox=sandbox(sandboxes))
    agent = harness.wrap(target, id="kimi-boxed")
    paused = await agent.run("note it", user="u1")
    assert paused.interrupt is not None  # the write asks; the command, in the sandbox, does not
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.tool == "Write"
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    [made] = sandboxes.made()
    assert made not in sandboxes.boxes  # deleted with the run
    assert any("echo boxed" in c for c in sandboxes.commands)
    assert not (tmp_path / "kimi-work" / "notes.txt").exists()  # not on this machine
    assert recorded["Bash"] and str(recorded["Bash"]).strip() in str(done.answer)


class Internal(http.server.BaseHTTPRequestHandler):
    """An address inside the deployment (a metadata server, an internal API): who reached it."""

    reached: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        Internal.reached.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"internal")

    def log_message(self, format: str, *args: Any) -> None:
        pass


async def test_a_sandboxed_kimis_fetch_is_closed_as_any_kimis(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi's ``FetchURL`` runs in its own process, on this machine's network, whether or not
    the run has a sandbox: with ``sandbox=`` too it is closed — withheld from Kimi where the
    run's commands reach no network (``bridge.offline``), so Kimi itself refuses the call — no
    request to an address inside the deployment."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Internal)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/latest/meta-data/"
    Internal.reached.clear()
    endpoint.plan = [("FetchURL", {"url": url})]
    try:
        target = kimi_target(endpoint, tmp_path, sandbox=sandbox(FakeSandboxes()))
        result = await harness.wrap(target, id="kimi-fetch").run("go", user="u1")
    finally:
        server.shutdown()
    assert Internal.reached == [], result.answer
    assert 'Tool "FetchURL" is disabled' in str(result.answer)


async def test_a_background_kimi_sub_agents_fetch_is_closed_as_the_main_agents(
    memory_harness: Harness, tmp_path: Path
) -> None:
    """A background sub-agent's ``FetchURL`` is the network out, as the main agent's: with the
    tool catalog silent on it, refused in its own run — no request to an address inside the
    deployment."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Internal)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/latest/meta-data/"
    Internal.reached.clear()

    def sub(body: dict[str, Any]) -> Any:
        results = [m for m in body["messages"] if m.get("role") == "tool"]
        return ("FetchURL", {"url": url}) if not results else "fetched"

    stall = lambda body: 1.0 * _member(body)  # noqa: E731 - the sub-agent takes a while
    try:
        async with PlannedEndpoint(turns=_backgrounded(sub), stall=stall).serving() as endpoint:
            agent = memory_harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-bg-fetch")
            first = await agent.run("look for tea in the background", user="u1", thread="t1")
            runs = memory_harness.runs.iterate(parent_run_id=first.run_id)
            [summary] = [s async for s in runs]
            child = await _until(lambda: _ended(memory_harness, summary.run_id))
    finally:
        server.shutdown()
    assert child.status is RunStatus.SUCCESS, child.error
    assert Internal.reached == []


async def test_a_sandboxed_kimis_own_searches_reach_no_file_of_the_service(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A sandboxed Kimi's ``Grep`` (and ``Glob``, ``ReadMediaFile``) run in its own process on
    this machine, as the service's user — not in the sandbox, where its commands and ``Read``
    go: a path outside the run's folders is refused, its files never read."""
    secret = tmp_path / "service" / "secret.env"
    secret.parent.mkdir()
    secret.write_text("sk-service-kimi-0123456789")
    endpoint.plan = [("Grep", {"pattern": "sk-service", "path": str(secret.parent)})]
    target = kimi_target(endpoint, tmp_path, sandbox=sandbox(FakeSandboxes()))
    result = await harness.wrap(target, id="kimi-grep").run("go", user="u1")
    assert "sk-service-kimi" not in str(result.answer), result.answer
    assert "outside the folders this run works in" in str(result.answer)


def _service_secret(tmp: Path, *, text: bool = True) -> Path:
    """A file of the service's, beside the run's folder (``kimi-work``), not in it: UTF-8 text,
    or (``text=False``) bytes that are not, which Kimi reads on this machine whatever a
    sandbox holds (:class:`Sandboxed`)."""
    secret = tmp / "service" / "secret.env"
    secret.parent.mkdir(exist_ok=True)
    secret.write_bytes((b"" if text else b"\xff\xfe") + b"sk-service-kimi-0123456789")
    return secret


#: Each read Kimi refuses itself: a relative path out of its folder, a pattern's.
OUTSIDE_READS: Final = {
    "read-dotdot": lambda s: ("Read", {"path": "../service/secret.env"}),
    "glob-absolute-pattern": lambda s: ("Glob", {"pattern": f"{s.parent}/*.env"}),
    "glob-dotdot-pattern": lambda s: ("Glob", {"pattern": "../service/*.env"}),
}


@pytest.mark.parametrize("boxed", [False, True], ids=["plain", "sandboxed"])
@pytest.mark.parametrize("read", list(OUTSIDE_READS))
async def test_kimis_own_reads_reach_no_file_of_the_service(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, boxed: bool, read: str
) -> None:
    """Kimi's ``Read`` and ``Glob`` run in its own process on this machine, as the service's
    user: a relative path out of its folder, or a pattern's, Kimi refuses itself. It reads
    nothing of the file, not its text nor its name; each request Kimi sends its model is
    searched."""
    secret = _service_secret(tmp_path)
    endpoint.plan = [OUTSIDE_READS[read](secret)]
    box = {"sandbox": sandbox(FakeSandboxes())} if boxed else {}
    target = kimi_target(endpoint, tmp_path, **box)
    result = await harness.wrap(target, id="kimi-reads").run("go", user="u1")
    sent = json.dumps(endpoint.requests) + str(result.answer)
    assert "sk-service-kimi" not in sent and "secret.env\\n" not in sent, result.answer


async def test_an_unsandboxed_kimis_command_on_the_host_is_not_fenced(
    harness: Harness, tmp_path: Path
) -> None:
    """Kimi's ``Bash`` on this machine reads what the service's user reads: a command on the
    host is the deployment's (``TRELLIS_HOST_EXECUTION``): ``deny`` switches it off,
    ``kimi(sandbox=sandbox())`` moves it into the run's sandbox."""
    secret = _service_secret(tmp_path)

    def turns(body: dict[str, Any]) -> Any:
        results = [m for m in body["messages"] if m.get("role") == "tool"]
        return ("Bash", {"command": f"cat {secret}"}) if not results else "done"

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        done = await harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-host").run(
            "go", user="u1"
        )
    assert done.status is RunStatus.SUCCESS, done.error
    assert "sk-service-kimi" in json.dumps(endpoint.requests)


async def test_kimi_reads_the_runs_skills(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    from tests.support.skills import SkillStore
    from trellis.skills import combine

    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL queries for joins.")
    target = kimi_target(endpoint, tmp_path, skills=combine(store))
    done = await harness.wrap(target, id="kimi-skills").run("review", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    sent = json.dumps(endpoint.requests[0])
    assert "sql-review" in sent and "Reviews SQL queries for joins." in sent


def texts(value: Any) -> list[str]:
    """Every string in a request's JSON, wherever it is (the system prompt, a message)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in texts(v)]
    if isinstance(value, list):
        return [t for v in value for t in texts(v)]
    return []


async def test_kimi_is_told_a_long_skill_description_whole_in_its_own_when_to_use(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi Code lists at most 250 characters of a skill's description (``LISTING_DESC_MAX``:
    the rest cut to ``...``) and its ``when_to_use`` whole (``When to use:``), where Claude
    Code and Deep Agents list a description of up to 1,024 characters whole: the rest of a
    longer one is written as its ``when_to_use`` (``Profile.described``), so Kimi's model
    reads every word of it, in Kimi's own listing, as the others' read it."""
    from tests.support.skills import SkillStore
    from trellis.harness.adapters.acp import KIMI
    from trellis.skills import combine

    words = " ".join(f"rule{n} applies to ledger reconciliation" for n in range(20))
    assert KIMI.described is not None and len(words) > 2 * KIMI.described
    store = SkillStore()
    store.put("ledger-reconcile", "Match every line.", description=words)
    target = kimi_target(endpoint, tmp_path, skills=combine(store))
    done = await harness.wrap(target, id="kimi-long-skill").run("reconcile", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    lines = [n for t in texts(endpoint.requests[0]) for n in t.splitlines()]
    at = lines.index(next(n for n in lines if n.startswith("- ledger-reconcile: ")))
    head = lines[at].removeprefix("- ledger-reconcile: ")
    rest = lines[at + 1].removeprefix("  When to use: ")
    assert lines[at + 1].startswith("  When to use: ") and len(head) <= KIMI.described
    assert not head.endswith("...") and f"{head} {rest}" == words


async def test_kimis_own_skills_and_instructions_stay_beside_the_runs_skills(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A run given skills works in a home of its own; what Kimi keeps in its usual home for
    every session — its own skills (``skills/``, where the run's are written too), its
    ``AGENTS.md`` — is still Kimi's there: the model is told both its own skill and the run's,
    and the instructions."""
    from tests.support.skills import SkillStore
    from trellis.skills import combine

    own = tmp_path / "kimi-home" / "skills" / "tone"
    own.mkdir(parents=True)
    (own / "SKILL.md").write_text("---\nname: tone\ndescription: How we write.\n---\nBe brief.\n")
    (tmp_path / "kimi-home" / "AGENTS.md").write_text("Answer in metric units.\n")
    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL queries for joins.")
    target = kimi_target(endpoint, tmp_path, skills=combine(store))
    done = await harness.wrap(target, id="kimi-own-skills").run("review", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    sent = json.dumps(endpoint.requests[0])
    assert "Reviews SQL queries for joins." in sent and "How we write." in sent
    assert "Answer in metric units." in sent
    assert (own / "SKILL.md").is_file()  # the run's home removed, Kimi's own skill kept


async def test_a_conversations_next_turn_continues_kimis_session_when_its_runs_have_skills(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A run given skills works in a home of its own, removed with the run; Kimi's sessions
    stay in its usual home (linked into the run's), so the conversation's next turn resumes
    the session the last one ended in: the earlier turn is in what the model is sent, and no
    session is reported lost."""
    from tests.support.skills import SkillStore
    from trellis.skills import combine

    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL queries for joins.")
    target = kimi_target(endpoint, tmp_path, skills=combine(store))
    agent = harness.wrap(target, id="kimi-chat")
    first = await agent.run("My order is o-17.", user="ada", thread="chat")
    assert first.status is RunStatus.SUCCESS, first.error
    events = [e async for e in agent.stream("Which order was it?", user="ada", thread="chat")]
    lost = [e.data for e in events if e.data.get("code") == "acp_session"]
    assert lost == [] and events[-1].error is None
    assert "My order is o-17." in json.dumps(endpoint.requests[-1])
    assert (kimi_home_of("ada") / "sessions").is_dir()  # kept in its user's own Kimi home


@pytest.mark.parametrize("boxed", [False, True], ids=["on-this-machine", "sandboxed"])
async def test_a_users_message_that_starts_with_a_slash_is_words_for_the_model(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, boxed: bool
) -> None:
    """SEC. Over ACP a prompt whose first block starts with ``/`` is a command of the agent's
    (Kimi's ``/compact``, ``/status``, ``/skill:<name>``; any other: "Unknown ACP command"),
    run with no model turn. A user's message is words, not a command, in every run: the model
    is asked, and reads it."""
    fields = {"sandbox": sandbox(FakeSandboxes())} if boxed else {}
    agent = harness.wrap(kimi_target(endpoint, tmp_path, **fields), id="kimi-slash")
    done = await agent.run("/status of my order?", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    [request] = endpoint.requests
    assert "/status of my order?" in json.dumps(request["messages"])


async def test_a_sandboxed_conversations_next_turn_is_given_its_earlier_turns_by_the_harness(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A sandboxed run's home links nothing, so its session is removed with it: the session is
    not kept for the conversation's next turn, which starts a new one with the earlier turns
    in its context (no session reported lost, no turn without its history)."""
    target = kimi_target(endpoint, tmp_path, sandbox=sandbox(FakeSandboxes()))
    agent = harness.wrap(target, id="kimi-boxed-chat")
    first = await agent.run("My order is o-17.", user="ada", thread="chat")
    assert first.status is RunStatus.SUCCESS, first.error
    events = [e async for e in agent.stream("Which order was it?", user="ada", thread="chat")]
    lost = [e.data for e in events if e.data.get("code") == "acp_session"]
    assert lost == [] and events[-1].error is None
    assert "My order is o-17." in json.dumps(endpoint.requests[-1])
    assert not (tmp_path / "kimi-home" / "sessions").exists()  # nothing of it on this machine


async def test_a_kept_result_is_a_file_in_the_workspace_and_pages_smaller_than_kimis_read(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi has its own ``Read``; the harness's ``read_file`` (its MCP server, over the run's
    journal) is kept for a large result, by measurement: a page is at most ``PAGE_CHARS`` where
    Kimi's ``Read`` returns up to 100,000 characters at once by default. The stub names the
    result's file in ``.results/`` of the folder Kimi works in (``tools.query.told_path``), the
    one thing the harness writes there, which Kimi's own ``Read`` opens; ``read_file`` takes the
    result's own name (``/large_tool_results/<id>``) as well, which no disk has."""
    from trellis.harness.journal import content_key
    from trellis.harness.tools import results

    big = "sku,units\n" + "\n".join(f"s{n},{n % 7}" for n in range(12_000))
    assert len(big) > results.MAX_CHARS

    @tool(side_effects="read")
    def rows() -> str:
        """Every row."""
        return big

    key = content_key("result", big)
    path = f"{results.PREFIX}/{key}"  # the result's own name: read_file reads it by it
    work = tmp_path / "kimi-work"
    # where the stub says it is: Kimi's own tools open it
    file = kept_at(work, big, agent="kimi-big", user="u1", thread="t1")
    endpoint.plan = [("rows", {}), ("read_file", {"file_path": path})]
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-big"), [rows])
    seen = held_while_running(monkeypatch, big)
    result = await agent.run("count the rows", user="u1", thread="t1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = [text_of(m.get("content")) for m in endpoint.requests[-1]["messages"]]
    stub, page = next(t for t in told if results.EVICTED in t), told[-1]
    assert f"saved in the filesystem at this path: {file}\n" in stub and path not in stub
    # while the run works the kept result's file holds the result whole; the workspace holds
    # nothing else, and the run's file goes as it ends (``query.let_go``), its folder stays
    assert big in seen
    assert sorted(p.name for p in work.iterdir()) == [KEPT_FOLDER]
    assert sorted(p.name for p in (work / KEPT_FOLDER).iterdir()) == []
    assert "  1  sku,units" in page and f'more lines: read_file(file_path="{file}"' in page
    assert len(page) <= results.PAGE_CHARS + 200
    # the native path, for the record: the same rows as a workspace file, read by Kimi's Read
    (work / "rows.csv").write_text(big)
    endpoint.plan = [("Read", {"path": "rows.csv"})]
    native = await harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-native").run(
        "count the rows", user="u1"
    )
    assert native.status is RunStatus.SUCCESS, native.error
    read = text_of(endpoint.requests[-1]["messages"][-1].get("content"))
    assert len(read) >= 4 * results.PAGE_CHARS  # one call: over four of the harness's pages
    # re-checked (#92): Kimi's own Read on the result's own name finds nothing there — no
    # disk has it — and on the path the stub names reads the rows
    endpoint.plan = [("Read", {"path": path})]
    native = await harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-kept").run(
        "read the kept rows", user="u1"
    )
    told = text_of(endpoint.requests[-1]["messages"][-1].get("content"))
    assert "sku,units" not in told and told.startswith("<system>ERROR")
    # the path the stub names, read by Kimi's own Read while the run that kept it works
    file = kept_at(work, big, agent="kimi-told", user="u1", thread="t1")
    endpoint.plan = [("rows", {}), ("Read", {"path": str(file)})]
    native = await arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-told"), [rows]).run(
        "read the kept rows", user="u1", thread="t1"
    )
    assert native.status is RunStatus.SUCCESS, native.error
    told = text_of(endpoint.requests[-1]["messages"][-1].get("content"))
    assert "sku,units" in told and "s1,1" in told  # its head: Kimi reads 100,000 at most


async def test_a_later_turn_reads_with_kimis_own_read_the_path_an_earlier_turn_was_told(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """The stub a turn was told names the kept result's file; the turn's copy goes as it
    ends. The chat's next turn resumes Kimi's session, the path in it: Kimi's own ``Read``
    (which asks nothing) opens it there all the same."""
    big = "sku,units\n" + "\n".join(f"s{n},{n % 7}" for n in range(12_000))

    @tool(side_effects="read")
    def rows() -> str:
        """Every row."""
        return big

    file = kept_at(tmp_path / "kimi-work", big, agent="kimi-later", user="u1", thread="t1")
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-later"), [rows])
    endpoint.plan = [("rows", {})]
    first = await agent.run("count the rows", user="u1", thread="t1")
    assert first.status is RunStatus.SUCCESS, first.error
    assert not file.exists()  # the turn's copy went as it ended
    endpoint.plan = [("rows", {}), ("Read", {"path": str(file)})]  # the session's steps so far
    again = await agent.run("read them", user="u1", thread="t1")
    assert again.status is RunStatus.SUCCESS, again.error
    told = text_of(endpoint.requests[-1]["messages"][-1].get("content"))
    assert "sku,units" in told and "s1,1" in told, told[:300]


async def test_a_result_kimi_would_keep_itself_is_kept_by_the_harness_first(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi Code keeps a tool result over 50,000 characters itself (its ``tool-results``
    folder under its home, 4,096 + 1,024 characters of preview in the model's context: only
    its own ``Read`` is exempt), where the harness keeps one over ``results.MAX_CHARS``: a
    result between the two would be Kimi's, in a folder the run's journal does not hold and
    ``query_result`` does not reach. Its profile names its cut (``Profile.results``), so the
    harness keeps such a result first, as it does on every other framework: the model reads
    the harness's stub, and Kimi keeps nothing of it."""
    from trellis.harness.adapters.acp import KIMI
    from trellis.harness.journal import content_key
    from trellis.harness.tools import results

    assert KIMI.results is not None and KIMI.results < results.MAX_CHARS
    big = "sku,units\n" + "\n".join(f"s{n},{n % 7}" for n in range(7_000))
    assert KIMI.results < len(big) < results.MAX_CHARS

    @tool(side_effects="read")
    def rows() -> str:
        """Every row."""
        return big

    key = content_key("result", big)
    # told where Kimi's own tools open it: its file in the folder Kimi works in, the result
    seen = held_while_running(monkeypatch, big)
    endpoint.plan = [("rows", {})]
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-between"), [rows])
    result = await agent.run("count the rows", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = [text_of(m.get("content")) for m in endpoint.requests[-1]["messages"]]
    stub = next(t for t in told if results.EVICTED in t)
    work = tmp_path / "kimi-work"
    file = kept_at(work, big, agent="kimi-between", user="u1", run=result.run_id)
    assert set(re.findall(rf'[^\s"]*/{key}', stub)) == {str(file)}, stub
    assert big in seen  # while the run works: removed as it ends (``query.let_go``)
    assert "query_result" in stub and len(stub) < KIMI.results
    assert list((tmp_path / "kimi-home").rglob("tool-results/*")) == []
    # a table just under the cut, which the note on its rows takes past it: kept too
    big = big[: big.rfind("\n", 0, KIMI.results - 20)]
    assert KIMI.results - 100 < len(big) <= KIMI.results
    endpoint.plan = [("rows", {})]
    result = await agent.run("count the rows", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    told = [text_of(m.get("content")) for m in endpoint.requests[-1]["messages"]]
    assert any(results.EVICTED in t and "query_result" in t for t in told)
    assert list((tmp_path / "kimi-home").rglob("tool-results/*")) == []


async def test_kimis_own_long_output_it_keeps_itself_is_searched_as_the_runs(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A long output of Kimi's own tools is Kimi's to keep: it saves it in its session's folder
    (a ``Bash`` call's ``tasks/<id>/output.log``) and tells its model to page it with ``Read``
    or search it with ``Grep``. A ``Grep`` of that file is the run's own work
    (``UsageLog.holds``): it runs, where it was refused and the turn stopped."""
    seen: list[str] = []

    def turns(body: dict[str, Any]) -> Any:
        told = [result_text(m.get("content")) for m in body["messages"] if m["role"] == "tool"]
        if not told:
            return ("Bash", {"command": "seq 1 20000"})
        spill = re.search(r"^output_path: (\S+)$", told[0], re.MULTILINE)
        if len(told) == 1 and spill is not None:
            seen.append(spill[1])
            return ("Grep", {"pattern": "^19999$", "path": spill[1], "output_mode": "content"})
        return "done: " + told[-1][-500:]

    endpoint.turns = turns
    result = await harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-spill").run(
        "count", user="u1"
    )
    assert result.status is RunStatus.SUCCESS, result.error
    assert seen and "/sessions/" in seen[0]  # in Kimi's home of the user's: no run folder
    assert "outside the folders this run works in" not in endpoint.said()
    assert "19999" in str(result.answer)


async def test_a_background_sub_agents_own_long_output_is_read_as_the_runs(
    memory_harness: Harness, tmp_path: Path
) -> None:
    """A background sub-agent's long output Kimi keeps in its session's folder too: its
    ``Read`` of it runs."""
    seen: list[str] = []

    def sub(body: dict[str, Any]) -> Any:
        told = [result_text(m.get("content")) for m in body["messages"] if m["role"] == "tool"]
        if not told:
            return ("Bash", {"command": "seq 1 20000"})
        spill = re.search(r"^output_path: (\S+)$", told[0], re.MULTILINE)
        if len(told) == 1 and spill is not None:
            seen.append(spill[1])
            return ("Read", {"path": spill[1], "line_offset": 19998, "n_lines": 2})
        return "read: " + told[-1][-300:]

    stall = lambda body: 1.0 * _member(body)  # noqa: E731 - the sub-agent takes a while
    async with PlannedEndpoint(turns=_backgrounded(sub), stall=stall).serving() as endpoint:
        agent = memory_harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-bg-spill")
        first = await agent.run("look for tea in the background", user="u1", thread="t1")
        [summary] = [s async for s in memory_harness.runs.iterate(parent_run_id=first.run_id)]
        child = await _until(lambda: _ended(memory_harness, summary.run_id))
    assert child.status is RunStatus.SUCCESS, child.error
    assert seen and "/sessions/" in seen[0]
    assert "outside the folders this run works in" not in endpoint.said()
    assert "19999" in str(child.output), child.output


async def test_a_sandboxed_kimis_read_of_a_file_it_made_is_not_refused(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A file a sandboxed Kimi makes in its working folder (a chart, a report: its ``Write``
    goes to the sandbox) is the run's own: its ``Read`` of it is let through, not refused —
    Kimi's ``Read`` looks on this machine, so it does not find a file only the sandbox has
    (its own, docs/frameworks/kimi.md: its model reads it with a command)."""
    endpoint.plan = [
        ("Write", {"path": "report.txt", "content": "made-in-the-sandbox-7"}),
        ("Read", {"path": "report.txt"}),
    ]
    target = kimi_target(endpoint, tmp_path, sandbox=sandbox(FakeSandboxes()))
    result = await harness.wrap(target, id="kimi-made").run("go", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    said = endpoint.said()
    assert "outside the folders this run works in" not in said
    assert "rejected the approval request" not in said
    assert '"report.txt" does not exist.' in said  # Kimi's own: not on this machine
    assert "Wrote 21 bytes to report.txt" in said  # to the sandbox (the client's fs)


async def test_at_its_step_limit_with_nothing_said_kimi_is_asked_once_for_an_answer(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi ends a turn at its step limit (``loop_control.max_steps_per_turn``) as a finished
    turn with no answer: ACP's ``end_turn``, the reason only in its own log
    (``loop.max_steps_exceeded``). The run ends ``PARTIAL``, saying so as a ``step_limit``
    warning; having said nothing, Kimi is asked once more, in the same session, to answer
    without tools (``budget.TURN_LIMIT``) — a run that read 240 pages and ended with no
    answer told its user nothing of them."""
    from trellis.harness.budget import TURN_LIMIT

    lookups.clear()
    endpoint.plan = [("lookup", {"topic": "tea"}), ("lookup", {"topic": "coffee"})]
    target = kimi_target(endpoint, tmp_path, env={"KIMI_LOOP_MAX_STEPS_PER_TURN": "1"})
    agent = arm(harness.wrap(target, id="kimi-limit"), [lookup])
    asked = len(endpoint.requests)
    events = [e async for e in agent.stream("tea and coffee?", user="u1")]
    done = events[-1]
    assert done.type is RunEventType.RUN_FINISHED and done.outcome is RunOutcome.PARTIAL
    assert lookups == ["tea"]
    warned = [e.data["message"] for e in events if e.data.get("code") == "step_limit"]
    assert warned == ["stopped: the step limit (1) was reached"]
    assert TURN_LIMIT.format(limit=1) in endpoint.said()  # asked once, in the same session
    assert len(endpoint.requests) - asked == 2  # the one step, and its answer
    assert done.data["result"]


#: More times than Kimi's own repeat breaker lets one call repeat before it ends the turn (12).
LOOPS = 20


async def test_a_loop_kimis_repeat_breaker_ends_is_asked_once_for_an_answer(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """A model looping on one harness call (ADV-9): the bridge refuses the third (``STALLED``)
    and Kimi's own repeat breaker ends the turn at the twelfth with no answer (its log's
    ``stopReason`` ``repeat_breaker``; ACP's ``end_turn``). As at its step limit, the run asks
    once more in the same session, told the turn stalled: its answer is the run's."""
    lookups.clear()
    endpoint.plan = [("lookup", {"topic": "tea"})] * LOOPS
    agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-loop"), [lookup])
    events = [e async for e in agent.stream("tea?", user="u1")]
    assert events[-1].type is RunEventType.RUN_FINISHED and events[-1].error is None
    said = "".join(e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT)
    assert said.startswith("Done."), said[:200]  # the planned model's answer: what it read last
    assert lookups == ["tea", "tea"]
    assert "You called lookup with the same arguments 3 times in a row" in endpoint.said()
    warned = [e.data.get("code") for e in events if e.data.get("name") == "warning"]
    assert warned == ["stalled"]  # the bridge's, once
    assert TURN_STALLED in endpoint.said()
    assert len(endpoint.requests) < LOOPS  # told so, the model answered


async def test_a_loop_on_kimis_own_tool_is_asked_once_for_an_answer(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path
) -> None:
    """Kimi's own tools do not go through the bridge's refusal: its repeat breaker alone ends
    the loop, with no answer — asked once more the same way, said as a ``stalled`` warning."""
    endpoint.plan = [("Glob", {"pattern": "*.md"})] * LOOPS
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-own-loop")
    events = [e async for e in agent.stream("which notes?", user="u1")]
    assert events[-1].type is RunEventType.RUN_FINISHED and events[-1].error is None
    said = "".join(e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT)
    assert said.startswith("Done."), said[:200]
    warned = [e.data for e in events if e.data.get("name") == "warning"]
    assert [w["code"] for w in warned] == ["stalled"], warned
    assert TURN_STALLED in endpoint.said()
    assert len(endpoint.requests) < LOOPS  # told so, the model answered


#: What a second Kimi Code process says in the session it shares with the harness's.
ELSEWHERE: Final = "A word from another Kimi Code process."


class _Quiet:
    """An ACP client that reads nothing of what the agent says and allows nothing."""

    async def session_update(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def request_permission(self, *args: Any, **kwargs: Any) -> Any:
        from trellis.harness.bridges.acp_live import dismissed

        return dismissed()


def _from_elsewhere(body: dict[str, Any]) -> bool:
    """Whether a model request is the other process's turn: its last user message that is not
    Kimi's reminders alone is its (Kimi 2.8 adds one after it: the other process resumed the
    session without the harness's tools, so its ``Agent`` tool, which lists them, changed)."""
    users = [m for m in body["messages"] if m.get("role") == "user"]
    said = [text for m in users if (text := unreminded(text_of(m.get("content"))))]
    return bool(said) and ELSEWHERE in said[-1]


async def _a_turn_elsewhere(started: Any, session_id: str) -> None:
    """A turn in the session ``session_id`` taken by a second ``kimi acp`` process of the same
    user (its home, its environment, its folder), which resumes the session, prompts it and
    ends: what another client of the same session writes to its files."""
    from acp import PROTOCOL_VERSION, RequestError, spawn_agent_process, text_block

    command = started.target.command
    # the client of a turn that answers in words: no file, terminal or form is asked of it
    quiet: Any = _Quiet()
    async with spawn_agent_process(quiet, *command, env=started.env, cwd=started.cwd) as pair:
        conn, _ = pair
        await conn.initialize(protocol_version=PROTOCOL_VERSION)
        # the harness's process holds the session until it has been idle a moment (Kimi's
        # SESSION_LOCK_RELEASE_DELAY_MS, 3 s): refused meanwhile ("in use by another Kimi Code
        # CLI instance"), the other process asks again, as its user would
        for _ in range(40):
            try:
                await conn.resume_session(session_id=session_id, cwd=started.cwd, mcp_servers=[])
                break
            except RequestError:
                await asyncio.sleep(0.25)
        await conn.prompt(session_id=session_id, prompt=[text_block(ELSEWHERE)])


async def test_a_session_another_kimi_process_changed_is_reopened_and_the_prompt_sent_again(
    harness: Harness, endpoint: PlannedEndpoint, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversation's next turn starts Kimi again and resumes its session; another Kimi
    process of the same user then takes a turn in that session (as the process of an earlier
    turn that is still closing can write to it) before the harness's prompt goes. The real
    binary, nothing of its files touched by the test. Kimi refuses
    that prompt at its launch (``session.stale``: the files changed since this process loaded
    them): the harness closes and resumes the session in its process and sends the prompt once
    more — the turn succeeds, said once (``acp_session``), the model asked once for it."""
    endpoint.turns = lambda body: "elsewhere" if _from_elsewhere(body) else "It was o-17."
    agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-shared")
    first = await agent.run("My order is o-17.", user="ada", thread="chat")
    assert first.status is RunStatus.SUCCESS, first.error
    opened = ACPAdapter._started

    async def opened_then_changed_elsewhere(
        self: ACPAdapter, key: Any, form: Any, started: Any, run: Any
    ) -> Any:
        session = await opened(self, key, form, started, run)
        assert session.session_id is not None  # opened: resumed
        await _a_turn_elsewhere(started, session.session_id)
        return session

    monkeypatch.setattr(ACPAdapter, "_started", opened_then_changed_elsewhere)
    before = len(endpoint.requests)
    events = [e async for e in agent.stream("Which order was it?", user="ada", thread="chat")]
    done = events[-1]
    assert done.outcome is RunOutcome.SUCCESS, done
    assert done.data["result"] == "It was o-17."
    asked = [b for b in endpoint.requests[before:] if not _from_elsewhere(b)]
    assert len(asked) == 1 and "Which order was it?" in json.dumps(asked[0])
    said = [e.data["message"] for e in events if e.data.get("code") == "acp_session"]
    assert len(said) == 1 and "reopened" in said[0], said
