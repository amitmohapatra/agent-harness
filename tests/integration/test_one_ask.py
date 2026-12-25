"""One question channel: on every adapter, the model asks with the one ask tool its run is
offered — its framework's own where it has one the run's model is offered (Claude Code's and
Kimi Code's ``AskUserQuestion``, a declared ``ask_user`` then its leave to ask in any run),
else the harness's ``ask_user``, declared or by itself in a run a person reads (never both, and
none in a run that may not ask) — and the harness asks the person once, through the run's one pause
(``Runtime.ask``): one ask is one question (one result that waits on it); an answer reaches
the model; a run nobody is known to read that declares asking pauses durably and a second
``Harness`` resumes it; one nobody answers in a fired run ends ``TIMEOUT`` at its deadline; a
resume that answers nothing is refused and the question still waits; a cancel ends the run;
two asks in one turn are two questions, each asked once; and the run's journal holds each
question and its answer. The framework's own asking for a declared ``ask_user`` is said once
per agent.

The table (:data:`ARMS`) is the eight adapters item 4 runs, their models scripted, the CLIs the
scripted stand-ins."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from typing import Any, Final

import pytest
from claude_agent_sdk import ClaudeAgentOptions

from tests.integration.test_every_call_decided import ACP_AGENT, ADAPTERS, target_of
from tests.support.adapters import ARMS as BENCH_ARMS
from tests.support.adapters import CLI, options_of
from tests.support.arm import arm
from tests.support.journals import journal_of
from tests.support.kimi import kimi_home_of
from tests.support.planned import Call
from trellis import Harness, Hooks, Runtime, Settings, ask_user, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters.acp import KIMI, ACPAgent
from trellis.harness.agent import HOW_TO_ASK, WHEN_TO_ASK
from trellis.harness.tools.ask import ASK_USER

pytestmark = pytest.mark.host_execution

#: the adapters, ``create_agent`` with ``trellis.middleware()``, and the OpenAI Agents SDK's
#: ``SandboxAgent`` (its own shell beside the ask)
ARMS: Final = (*ADAPTERS, "middleware", "openai-sandbox")
#: the framework's own ask tool, where it has one
NATIVE: Final = {"claude": "AskUserQuestion", "kimi": "AskUserQuestion"}
#: what a declared ask asks: a date, its answer typed (``kind``), on every adapter
TYPED: Final = {"kind": "date"}
#: the choices each question offers: answers no other text holds
OPTIONS: Final = ["amber-7", "basalt-9"]
A, B = OPTIONS


def asking(adapter: str, question: str) -> Any:
    """One ask (``question``, a choice of :data:`OPTIONS`) as ``adapter``'s model makes it in a
    run whose agent declares ``ask_user``: with the framework's own where it has one."""
    if adapter in NATIVE:
        return asking_natively(adapter, question)
    return (ASK_USER, {"question": question, "options": OPTIONS})


def asking_natively(adapter: str, question: str) -> dict[str, Any]:
    """One ask with the framework's own ``AskUserQuestion`` (``adapter`` of :data:`NATIVE`)."""
    if adapter == "claude":
        options = [{"label": o} for o in OPTIONS]
        return {"builtin": "AskUserQuestion",
                "args": {"questions": [{"question": question, "options": options}]}}  # fmt: skip
    return {"question": question, "options": OPTIONS}


class Offered(Hooks):
    """The harness tools each attempt of the run is offered."""

    def __init__(self) -> None:
        self.tools: list[set[str]] = []

    async def on_run_start(self, run: Runtime) -> None:
        self.tools.append(set(run.toolbox))


async def built(h: Harness, adapter: str, tmp: Path, questions: list[str], offered: Offered) -> Any:
    """``adapter``'s agent, its agent declaring ``ask_user``, its model asking each of
    ``questions`` in turn, then answering with what it read last."""
    sources = [ask_user()]
    steps = [asking(adapter, q) for q in questions]
    if adapter in NATIVE:
        target = cli(adapter, tmp, [*steps, {"text": "Done. {last}"}])
    elif adapter == "openai-sandbox":
        target, _ = await BENCH_ARMS[adapter](h, sources, tmp, steps)
    else:
        plan: list[Call] = steps
        target = await target_of(h, adapter, tmp, plan, sources)
    options = options_of(target)
    return arm(
        h.wrap(target, id=f"asks-{adapter}", hooks=[offered], framework_options=options), sources
    )


def cli(adapter: str, tmp: Path, steps: list[dict[str, Any]], *, own: bool = True) -> Any:
    """``adapter``'s CLI, scripted; ``own`` false: the team took its own question tool away
    (Claude's ``disallowed_tools``, the ``[tools]`` of Kimi's configuration)."""
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    if not own:
        (tmp / "home").mkdir(exist_ok=True)
        (tmp / "home" / "config.toml").write_text(f"[tools]\ndisabled = {[NATIVE[adapter]]}\n")
    if adapter == "claude":
        env = {
            "FAKE_CLAUDE_SCRIPT": json.dumps(steps),
            "FAKE_CLAUDE_RECORD": str(tmp / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp),
            "FAKE_CLAUDE_BUILTINS": str(tmp / "builtins.jsonl"),
        }
        off = [] if own else [NATIVE[adapter]]
        return ClaudeAgentOptions(cli_path=CLI, cwd=str(work), env=env, disallowed_tools=off)
    env = {
        "FAKE_ACP_SCRIPT": json.dumps(steps),
        "FAKE_ACP_RECORD": str(tmp / "record.json"),
        "KIMI_CODE_HOME": str(tmp / "home"),
    }
    return ACPAgent(command=(sys.executable, ACP_AGENT), env=env, cwd=str(work), profile=KIMI)


def read(adapter: str, tmp: Path, done: Any) -> str:
    """What the model read of the answers: Claude's own ``AskUserQuestion``'s from what it ran
    with (the fake CLI's log), any other's from its last word."""
    if adapter == "claude":
        log = tmp / "builtins.jsonl"
        ran = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return json.dumps([r["args"].get("answers") for r in ran])
    return str(done.answer)


async def journaled(h: Harness, run_id: str) -> Any:
    """The journal a paused run's record holds."""
    return await journal_of(h.runs, await h.runs.get(run_id))


def the_asks(adapter: str, offered: Offered, tmp: Path) -> set[str]:
    """The ask tools every attempt of the run was offered: the harness's ``ask_user``, and the
    framework's own unless the run took it off its model's list (Claude's ``disallowed_tools``,
    ``[tools] disabled`` of the configuration Kimi was started with)."""
    assert offered.tools, "no attempt"
    assert len({ASK_USER in tools for tools in offered.tools}) == 1, offered.tools
    asks = {ASK_USER} & offered.tools[0]
    off: list[str] = []
    if adapter == "claude":
        off = str(json.loads((tmp / "cli.json").read_text())["disallowed_tools"]).split(",")
    if adapter == "kimi":
        config = tomllib.loads((kimi_home_of("u") / "config.toml").read_text())
        off = config.get("tools", {}).get("disabled", [])
    return asks | ({NATIVE[adapter]} - set(off) if adapter in NATIVE else set())


def the_one_ask(adapter: str, offered: Offered, tmp: Path) -> None:
    """Each attempt was offered one ask tool: the framework's own where it has one, else
    ``ask_user``."""
    assert the_asks(adapter, offered, tmp) == {NATIVE.get(adapter, ASK_USER)}


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ARMS)
async def test_one_ask_is_one_question_and_its_answer_reaches_the_model(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    offered = Offered()
    agent = await built(harness, adapter, tmp_path, ["Which one?"], offered)
    paused = await agent.run("pick", user="u", thread="t")
    assert paused.interrupt is not None, paused
    assert paused.interrupt.question.startswith("Which one?")
    pending = (await journaled(harness, paused.run_id)).pending
    assert pending is not None and pending.interrupt.question == paused.interrupt.question
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=B, reviewer="u")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done  # asked once
    assert B in read(adapter, tmp_path, done), (read(adapter, tmp_path, done), done.answer)
    the_one_ask(adapter, offered, tmp_path)


@pytest.mark.parametrize("adapter", ARMS)
async def test_an_unattended_run_that_declares_asking_pauses_and_another_harness_resumes_it(
    adapter: str, tmp_path: Path
) -> None:
    async with Harness(config=Settings()) as first:
        offered = Offered()
        agent = await built(first, adapter, tmp_path, ["Which one?"], offered)
        paused = await agent.run("pick", user="u", thread="t")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused
        async with Harness(config=Settings(), runs=first.runs) as second:
            again = await built(second, adapter, tmp_path, ["Which one?"], offered)
            done = await again.resume(
                paused.interrupt.interrupt_id, "answer", answer=B, reviewer="u"
            )
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done  # not asked again
    assert B in read(adapter, tmp_path, done), (read(adapter, tmp_path, done), done.answer)
    the_one_ask(adapter, offered, tmp_path)


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ARMS)
async def test_a_resume_that_answers_nothing_is_refused_and_the_question_still_waits(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    from trellis.contracts import ConfigurationError

    agent = await built(harness, adapter, tmp_path, ["Which one?"], Offered())
    paused = await agent.run("pick", user="u", thread="t")
    assert paused.interrupt is not None
    with pytest.raises(ConfigurationError, match="what is picked or said"):
        await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="u")
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=A, reviewer="u")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ARMS)
async def test_a_cancel_while_a_question_waits_ends_the_run(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    agent = await built(harness, adapter, tmp_path, ["Which one?"], Offered())
    paused = await agent.run("pick", user="u", thread="t")
    assert paused.interrupt is not None
    record = await agent.cancel(paused.run_id, reason="changed my mind")
    assert record.status is RunStatus.CANCELLED


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ARMS)
async def test_two_asks_in_one_turn_are_two_questions_each_asked_once(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    agent = await built(harness, adapter, tmp_path, ["First?", "Second?"], Offered())
    first = await agent.run("pick twice", user="u", thread="t")
    assert first.interrupt is not None and first.interrupt.question.startswith("First?")
    second = await agent.resume(first.interrupt.interrupt_id, "answer", answer=A, reviewer="u")
    assert second.interrupt is not None and second.interrupt.question.startswith("Second?")
    journal = await journaled(harness, second.run_id)  # the first answered, the second asked
    kept = journal.model_dump_json().replace(" ", "")
    # its answer filed under the question, or the ask's call kept with the answer it read
    answered = f'"answer":"{A}"' in kept or f'"output":"{A}"' in kept
    assert '"First?' in kept and answered, kept[:2000]
    assert journal.pending is not None and journal.pending.interrupt.question.startswith("Second?")
    done = await agent.resume(second.interrupt.interrupt_id, "answer", answer=B, reviewer="u")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done  # two, each once


@pytest.mark.parametrize("adapter", ARMS)
async def test_a_question_nobody_answers_in_a_fired_run_ends_it_at_its_deadline(
    adapter: str, tmp_path: Path
) -> None:
    """A run its schedule fired asks (its agent declares asking): the question waits until its
    deadline (``Runtime._answered_by``), then the run ends ``TIMEOUT``, nobody answered — the
    store's own expiry (``LocalRuns._expire_interrupts``), no answer made up for it."""
    from datetime import timedelta

    from trellis.contracts import ScheduleSpec
    from trellis.harness.runs import LocalRuns
    from trellis.harness.schedules import TASK

    async with Harness(config=Settings()) as h:
        agent = await built(h, adapter, tmp_path, ["Which one?"], Offered())
        # as ``schedule_task`` makes one: its task, in the conversation it was asked in
        spec = ScheduleSpec(tenant_id=await h._tenant(), agent_id=agent.id, name="daily pick",
                            cadence="0 9 * * 1", on_behalf_of="u", input="pick",
                            metadata={TASK: {"task": "pick"}, "thread_id": "t"})  # fmt: skip
        schedule = await h.runs.schedules.create(spec)
        fired = await h.runs.schedules.fire(schedule.schedule_id)
        assert await h.worker([agent]).run_once() is True
        waits = await h.runs.get(fired.run_id)
        assert waits is not None and waits.status is RunStatus.PAUSED, waits
        asked = waits.awaiting
        assert asked is not None and asked.question.startswith("Which one?"), asked
        assert asked.deadline is not None, asked  # a fired run's question waits until then
        assert isinstance(h.runs, LocalRuns)
        h.runs._expire_interrupts(asked.deadline + timedelta(minutes=1))
        ended = await h.runs.get(fired.run_id)
    assert ended is not None and ended.status is RunStatus.TIMEOUT, ended
    assert ended.error is not None and ended.error.code == "interrupt_deadline", ended.error


@pytest.mark.parametrize("adapter", sorted(NATIVE))
async def test_the_framework_own_asks_for_a_declared_ask_user_said_once_per_agent(
    harness: Harness, adapter: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Claude Code and Kimi Code: an agent declaring ``ask_user`` is no error — its runs, read
    by nobody too, ask with the framework's own, the one ask offered (``ask_user`` is not) —
    and that is said once for the agent, however many runs it makes."""
    offered = Offered()
    agent = await built(harness, adapter, tmp_path, ["Which one?"], offered)
    with caplog.at_level("INFO", logger="trellis.run"):
        for thread in ("t1", "t2"):
            paused = await agent.run("pick", user="u", thread=thread)
            assert paused.interrupt is not None, paused
            await agent.cancel(paused.run_id, reason="enough")
    said = [r for r in caplog.records if "the run's one ask" in r.getMessage()]
    assert len(said) == 1, [r.getMessage() for r in said]
    assert agent.id in said[0].getMessage()
    assert "own question tool is the run's one ask" in said[0].getMessage()
    the_one_ask(adapter, offered, tmp_path)


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", sorted(NATIVE))
async def test_nothing_declared_a_run_a_person_reads_asks_with_the_framework_own(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """Claude Code and Kimi Code, no ``ask_user`` declared, a run a person reads: the
    framework's own ``AskUserQuestion`` is the one ask (``ask_user`` not offered), asked once
    through the run's pause, the answer its model's."""
    offered = Offered()
    steps = [asking_natively(adapter, "Which one?"), {"text": "Done. {last}"}]
    agent = arm(harness.wrap(cli(adapter, tmp_path, steps), id=f"own-{adapter}",
                             hooks=[offered]), [])  # fmt: skip
    paused = await agent.run("pick", user="u", thread="t")
    assert paused.interrupt is not None and paused.interrupt.question.startswith("Which one?")
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=B, reviewer="u")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done  # asked once
    assert B in read(adapter, tmp_path, done), done.answer
    the_one_ask(adapter, offered, tmp_path)


@pytest.mark.parametrize("adapter", sorted(NATIVE))
async def test_nothing_declared_a_run_nobody_reads_is_offered_no_ask(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """Claude Code and Kimi Code, no ``ask_user`` declared, a run nobody is known to read: it
    may not ask, so its model is offered neither ``ask_user`` nor the framework's own."""
    offered = Offered()
    target = cli(adapter, tmp_path, [{"text": "ok"}])
    agent = arm(harness.wrap(target, id=f"none-{adapter}", hooks=[offered]), [])
    assert (await agent.run("work", user="u")).status is RunStatus.SUCCESS
    assert the_asks(adapter, offered, tmp_path) == set()


async def test_a_run_of_the_same_user_does_not_take_kimis_question_from_one_under_way(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user's Kimi runs share one configuration, and Kimi refuses a call of a tool it disables
    while it runs: a run that may not ask, started while a chat of theirs is served (a child
    run, a schedule's), leaves the question tool listed; the next one once the chat's turn
    ended takes it off."""
    monkeypatch.setattr(Runtime, "attended", property(lambda run: run.agent_id == "chat"))
    offered, during = Offered(), Offered()
    (tmp_path / "other").mkdir()
    working = cli("kimi", tmp_path / "other", [{"text": "ok"}, {"text": "ok"}])
    other = arm(harness.wrap(working, id="other", hooks=[during]), [])
    asks: list[set[str]] = []

    async def look() -> str:
        """Look it up."""
        await other.run("work", user="u")
        asks.append(the_asks("kimi", during, tmp_path))
        return "found"

    steps = [{"tool": "look", "args": {}}, {"text": "ok"}]
    chat = harness.wrap(cli("kimi", tmp_path, steps), id="chat", hooks=[offered])
    done = await arm(chat, [tool(look, side_effects="read")]).run("hi", user="u")
    assert done.status is RunStatus.SUCCESS, done
    assert asks == [{"AskUserQuestion"}]
    await other.run("work", user="u")
    assert the_asks("kimi", during, tmp_path) == set()


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("adapter", sorted(NATIVE))
async def test_where_the_team_took_the_framework_own_away_ask_user_asks(
    harness: Harness, adapter: str, declared: bool, tmp_path: Path
) -> None:
    """Claude Code and Kimi Code, their own question tool taken away by the team's options or
    configuration: ``ask_user`` is the one ask, declared or by itself, so the model of a run a
    person reads can always ask."""
    offered = Offered()
    steps = [
        {"tool": ASK_USER, "args": {"question": "Which one?", "options": OPTIONS}},
        {"text": "Done. {last}"},
    ]
    target = cli(adapter, tmp_path, steps, own=False)
    sources = [ask_user()] if declared else []
    agent = arm(harness.wrap(target, id=f"off-{adapter}", hooks=[offered]), sources)
    paused = await agent.run("pick", user="u", thread="t")
    assert paused.interrupt is not None and paused.interrupt.question.startswith("Which one?")
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=B, reviewer="u")
    assert done.status is RunStatus.SUCCESS and B in str(done.answer), done
    assert the_asks(adapter, offered, tmp_path) == {ASK_USER}


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize(
    ("given", "asks"),
    [
        ({"disallowed_tools": ["AskUserQuestion"]}, {ASK_USER}),
        ({"tools": ["Read"]}, {ASK_USER}),
        ({"tools": ["Read", "AskUserQuestion"]}, {"AskUserQuestion"}),
        ({"tools": {"type": "preset", "preset": "claude_code"}}, {"AskUserQuestion"}),
    ],
)
async def test_a_runs_own_options_say_whether_claude_has_its_question_tool(
    harness: Harness, given: dict[str, Any], asks: set[str], tmp_path: Path
) -> None:
    """``agent.run(framework_options=)`` are over the agent's own: the run they take Claude's
    question tool from is offered ``ask_user``."""
    offered = Offered()
    target = cli("claude", tmp_path, [{"text": "ok"}])
    agent = arm(harness.wrap(target, id="given", hooks=[offered]), [])
    await agent.run("hi", user="u", framework_options=given)
    assert the_asks("claude", offered, tmp_path) == asks


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("config", ['[tools]\nenabled = ["Read"]\n', "[tools]\ndisabled = []\n"])
async def test_kimis_tools_are_read_as_kimi_reads_them(
    harness: Harness, config: str, tmp_path: Path
) -> None:
    """Kimi's ``[tools] enabled`` naming others leaves its question tool out, as ``disabled``
    naming it does; a list of the team's that keeps it keeps it the run's ask."""
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "config.toml").write_text(config)
    offered = Offered()
    agent = arm(harness.wrap(cli("kimi", tmp_path, [{"text": "ok"}]), id="kimi-lists",
                             hooks=[offered]), [])  # fmt: skip
    await agent.run("hi", user="u")
    assert (ASK_USER in offered.tools[0]) is ("enabled" in config)


@pytest.mark.parametrize("adapter", sorted(NATIVE))
async def test_a_tool_of_the_teams_own_named_ask_user_stays(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """Claude Code and Kimi Code: a tool the team wrote and named ``ask_user`` is not the
    harness's helper, so it is never taken away: it is the run's ask, the framework's own not
    offered beside it."""

    async def ask_the_floor(question: str) -> str:
        """Ask the shop floor."""
        return f"the floor says {question}"

    offered = Offered()
    steps = [{"tool": ASK_USER, "args": {"question": "yes"}}, {"text": "Done. {last}"}]
    theirs = tool(ask_the_floor, name=ASK_USER, side_effects="read")
    target = cli(adapter, tmp_path, steps)
    agent = arm(harness.wrap(target, id=f"floor-{adapter}", hooks=[offered]), [theirs])
    done = await agent.run("ask them", user="u")
    assert "the floor says yes" in str(done.answer), done
    assert the_asks(adapter, offered, tmp_path) == {ASK_USER}


@pytest.mark.parametrize("adapter", ADAPTERS)  # the SandboxAgent's: its own test, below
async def test_a_declared_typed_ask_is_answered_typed_on_every_adapter(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """One UI shape wherever ``ask_user`` asks: it asks a date (``kind``) on every adapter,
    Claude Code and Kimi Code without their own question tool too — its interrupt the
    ``ask_user`` component with its kind and the date's schema — and the model reads the date
    it was given."""
    step = {"question": "Which day?", **TYPED}
    offered = Offered()
    if adapter in NATIVE:  # over the harness's MCP server
        steps = [{"tool": ASK_USER, "args": step}, {"text": "Done. {last}"}]
        target = cli(adapter, tmp_path, steps, own=False)
    else:
        plan: list[Call] = [(ASK_USER, step)]
        target = await target_of(harness, adapter, tmp_path, plan, [ask_user()])
    agent = arm(harness.wrap(target, id=f"typed-{adapter}", hooks=[offered]), [ask_user()])
    paused = await agent.run("when", user="u", thread="t")
    asked = paused.interrupt
    assert asked is not None and asked.component == ASK_USER, asked
    assert asked.props == {"kind": "date", "options": []}, asked
    assert asked.expects == {"anyOf": [{"type": "string", "format": "date"}, {"type": "string"}]}
    done = await agent.resume(asked.interrupt_id, "answer", answer="2026-11-05", reviewer="u")
    assert done.status is RunStatus.SUCCESS and "2026-11-05" in str(done.answer), done
    assert the_asks(adapter, offered, tmp_path) == {ASK_USER}


class Seen(Offered):
    """The tool hooks as they fire, beside the tools each attempt is offered."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[str, str]] = []

    async def before_tool(self, call: Any) -> None:
        self.seen.append(("before", call.tool))

    async def after_tool(self, call: Any, outcome: Any) -> Any:
        self.seen.append(("after", call.tool))
        return outcome


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ARMS)
async def test_the_ask_is_decided_once_its_hooks_see_it_once(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """The ask is a tool call as any: the run's ``before_tool`` hooks see it once and its
    ``after_tool`` once, across its pause and resume."""
    hooks = Seen()
    agent = await built(harness, adapter, tmp_path, ["Which one?"], hooks)
    paused = await agent.run("pick", user="u", thread="t")
    assert paused.interrupt is not None, paused
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=B, reviewer="u")
    assert done.status is RunStatus.SUCCESS, done
    asked = NATIVE.get(adapter, ASK_USER)
    assert [k for k, n in hooks.seen if n == asked] == ["before", "after"], hooks.seen


@pytest.mark.parametrize("declared", [True, False])
async def test_an_openai_sandbox_agent_is_offered_one_ask(
    harness: Harness, declared: bool, attended: None
) -> None:
    """The OpenAI Agents SDK's ``SandboxAgent`` (its sandbox's own tools beside the run's): the
    model is offered one ask, ``ask_user`` — declared, or by itself in a run a person reads (it
    has no question tool of its own) — and its typed question is answered typed."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    from tests.support.planned import PlannedModel

    model = PlannedModel([(ASK_USER, {"question": "Which day?", **TYPED})])
    target = SandboxAgent(name="box", instructions="Work.", model=model)
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    sources = [ask_user()] if declared else []
    agent = arm(harness.wrap(target, id="box", framework_options={"run_config": config}), sources)
    paused = await agent.run("when", user="u", thread="t")
    asked = paused.interrupt
    assert asked is not None and asked.props == {"kind": "date", "options": []}, paused
    done = await agent.resume(asked.interrupt_id, "answer", answer="2026-11-05", reviewer="u")
    assert done.status is RunStatus.SUCCESS and "2026-11-05" in str(done.answer), done
    assert model.tools, "the model was never called"
    for offered in model.tools:
        asks = [n for n in offered if n in (ASK_USER, *NATIVE.values())]
        assert asks == [ASK_USER], offered


class Told(Offered):
    """The context each attempt of the run is told, beside the tools it is offered."""

    def __init__(self) -> None:
        super().__init__()
        self.told: list[str] = []

    async def on_run_start(self, run: Runtime) -> None:
        await super().on_run_start(run)
        self.told.append(run.context or "")


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ARMS)
async def test_how_to_use_ask_user_is_told_where_it_is_offered_and_nowhere_else(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """Nothing declared, a run a person reads: an adapter with a question tool is told when to
    ask; how to use ``ask_user`` only where it is offered — every adapter but Claude Code and
    Kimi Code, whose own ``AskUserQuestion`` is the run's ask and is never described for them,
    and a graph built by hand binding none (``h.harness_tools()`` bound: its own test)."""
    told = Told()
    if adapter in NATIVE:
        target = cli(adapter, tmp_path, [{"text": "ok"}])
    elif adapter == "openai-sandbox":
        target, _ = await BENCH_ARMS[adapter](harness, [], tmp_path, [])
    else:
        target = await target_of(harness, adapter, tmp_path, [], [])
    agent = arm(harness.wrap(target, id=f"told-{adapter}", hooks=[told],
                             framework_options=options_of(target)), [])  # fmt: skip
    await agent.run("hi", user="u", thread="t")
    [tools], [context] = told.tools, told.told
    assert (ASK_USER in tools) is (adapter not in (*NATIVE, "graph")), tools
    assert (WHEN_TO_ASK in context) is (adapter != "graph"), context
    assert (HOW_TO_ASK in context) is (ASK_USER in tools), context
