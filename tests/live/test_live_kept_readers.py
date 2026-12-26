"""Real models reading what the harness keeps: a large result with the framework's own file tool
where it has one and with ``read_file`` where it has none, and an earlier run's answer and file at
their addresses, on every engine. The word asked for is on a line no preview shows, so a right
answer means the file, or its page, was read. Proposed for ``tests/live/``; not run yet."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Final

import pytest

from tests.live.conftest import live_harness
from tests.live.engines import BUILDS, Built, Kit, Made, engines, made
from trellis import current, tool
from trellis.contracts import RunStatus
from trellis.harness.adapters import acp, claude
from trellis.harness.sandbox import sandbox

pytestmark = [pytest.mark.live, pytest.mark.timeout(1300)]

WORD: Final = "marmalade"
CODE: Final = "QX-7731"
#: Over every cut, no table: line 7,713 alone holds the word.
LOG: Final = "\n".join(
    f"entry {n:05d}: {f'the code word is {WORD}' if n == 7_713 else 'nothing to report here'}"
    for n in range(1, 12_001)
)
#: The same on one line, as JSON on one line is.
ONE_LINE: Final = LOG.replace("\n", " | ")
OWN: Final = {"Read", "Grep", "Bash"}
FIND: Final = "Call get_log once. Then read the saved log and tell me the code word in entry 07713."
AGAIN: Final = "Open the same saved log file again, do not call get_log, and quote entry 07713."
#: The same asked of the agent's own file tools: both readers are offered, the model's to pick.
ITSELF: Final = " Open the file with your own Grep or Read tool, not query_result or read_file."
CLIS: Final = engines(only=("claude_agent_sdk", "kimi"))


@tool(side_effects="read")
def get_log() -> str:
    """The whole service log, one entry a line."""
    return LOG


@tool(side_effects="read", name="get_log")
def get_one_line_log() -> str:
    """The whole service log, on one line."""
    return ONE_LINE


@tool(side_effects="read")
async def keep_figures() -> str:
    """Make this week's figures and keep them for the user as the file figures.csv."""
    runtime = current()
    assert runtime is not None
    await runtime.save_file("figures.csv", b"region,total\nnorth,4150\n", source="keep_figures")
    return f"kept; the reference is {CODE}"


def _with(monkeypatch: pytest.MonkeyPatch, engine: str, **changes: Any) -> None:
    """``engine`` built with ``changes`` to its target (Claude's: its ``Read`` and shell given)."""
    build = BUILDS[engine]

    async def changed(h: Any, kit: Kit, tmp: Path) -> Built:
        built = await build(h, kit, tmp)
        given = {"tools": sorted(OWN)} if engine == "claude_agent_sdk" else {}
        target = dataclasses.replace(built.target, **{**given, **changes})
        return dataclasses.replace(built, target=target)

    monkeypatch.setitem(BUILDS, engine, changed)


def _opened(agent: Made, *names: str) -> list[str]:
    """The calls of ``names`` that named a kept result, as asked for."""
    kept = ("/.results/", "/large_tool_results/")
    return [
        c.tool for c in agent.seen.asked if c.tool in names and any(k in str(c.args) for k in kept)
    ]


def _said(agent: Made, result: Any) -> str:
    """What a failed case shows: each call, the ends of how it ended, and the answer."""
    ends = [
        (c.tool, dict(c.args), len(str(o)), str(o)[:400], str(o)[-400:])
        for c, o in agent.seen.ended
    ]
    asked = [(c.tool, dict(c.args)) for c in agent.seen.asked]
    return f"asked={asked} ended={ends} answer={str(result.answer)[:600]}"


@pytest.mark.parametrize("engine", CLIS)
async def test_a_cli_opens_its_kept_result_itself_and_again_after_a_restart(
    engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with(monkeypatch, engine)
    async with live_harness(host_execution="allow") as h:
        agent = await made(engine, h, Kit([get_log]), tmp_path, "own-read")
        first = await agent.run(FIND + ITSELF, user="ada", thread="t1")
        assert first.status is RunStatus.SUCCESS and WORD in str(first.answer), first
        assert _opened(agent, *OWN) and not _opened(agent, "read_file"), _said(agent, first)
        before = len(agent.seen.asked)
        await agent.agent.aclose()  # its live process gone: the next turn resumes the session
        second = await agent.run(AGAIN + ITSELF, user="ada", thread="t1")
        assert second.status is RunStatus.SUCCESS and WORD in str(second.answer), second
        assert any(c.tool in OWN for c in agent.seen.asked[before:]), agent.seen.asked


@pytest.mark.parametrize(
    "changes",
    [
        {"permission_mode": "dontAsk"},
        {"sandbox": {"enabled": True, "allowUnsandboxedCommands": False}},
    ],
    ids=["dont-ask", "bash-sandbox"],
)
@pytest.mark.parametrize("engine", engines(only=("claude_agent_sdk",)))
async def test_claude_opens_it_under_its_stricter_modes(
    engine: str, changes: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with(monkeypatch, engine, **changes)
    async with live_harness(host_execution="allow") as h:
        agent = await made(engine, h, Kit([get_log]), tmp_path, "modes")
        done = await agent.run(FIND + ITSELF, user="ada")
        assert done.status is RunStatus.SUCCESS and WORD in str(done.answer), done
        assert _opened(agent, *OWN), _said(agent, done)


@pytest.mark.parametrize("engine", engines(only=("claude_agent_sdk",)))
async def test_claude_without_read_pages_with_read_file(engine: str, tmp_path: Path) -> None:
    async with live_harness() as h:  # the engine as built: no built-in tool
        agent = await made(engine, h, Kit([get_log]), tmp_path, "no-read")
        done = await agent.run(FIND, user="ada")
        assert done.status is RunStatus.SUCCESS and WORD in str(done.answer), done
        assert _opened(agent, "read_file", "query_result"), agent.seen.asked


@pytest.mark.parametrize("engine", CLIS)
async def test_a_result_on_one_line_is_read(
    engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which reader it took is printed: the stub names ``read_file``."""
    _with(monkeypatch, engine)
    async with live_harness(host_execution="allow") as h:
        agent = await made(engine, h, Kit([get_one_line_log]), tmp_path, "one-line")
        done = await agent.run(FIND, user="ada")
        print(engine, [c.tool for c in agent.seen.asked])
        assert done.status is RunStatus.SUCCESS and WORD in str(done.answer), done


@pytest.mark.parametrize("engine", engines(only=("kimi",)))
async def test_a_sandboxed_kimi_opens_it_itself(
    engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with(monkeypatch, engine, sandbox=sandbox())
    async with live_harness(host_execution="allow") as h:
        agent = await made(engine, h, Kit([get_log]), tmp_path, "boxed")
        done = await agent.run(FIND, user="ada")
        assert done.status is RunStatus.SUCCESS and WORD in str(done.answer), done
        assert not _opened(agent, "read_file"), agent.seen.asked


@pytest.mark.parametrize("engine", CLIS)
async def test_a_session_from_before_the_folders_goes_on(
    engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its first turn is told the old path (``<cwd>/.results/<id>``), its second runs this
    release: whatever the model opens, it gets to the entry."""
    _with(monkeypatch, engine)
    async with live_harness(host_execution="allow") as h:
        agent = await made(engine, h, Kit([get_log]), tmp_path, "older")
        with monkeypatch.context() as older:
            for module in (acp, claude):
                older.setattr(module, "kept_folder", lambda cwd, run: f"{cwd}/.results")
            first = await agent.run(FIND, user="ada", thread="t1")
            assert first.status is RunStatus.SUCCESS, first
        await agent.agent.aclose()
        second = await agent.run(AGAIN, user="ada", thread="t1")
        print(engine, [(c.tool, dict(c.args)) for c in agent.seen.asked])
        assert second.status is RunStatus.SUCCESS and WORD in str(second.answer), second


@pytest.mark.parametrize("engine", engines(without=("function",)))
async def test_a_later_run_reads_an_earlier_runs_answer_and_file(
    engine: str, tmp_path: Path
) -> None:
    """In another chat, by the addresses ``list_runs`` gives (a function's code is given no
    ``read_file``). The arms with no row in ``BUILDS`` — a hand-built graph with
    ``h.harness_tools()``, ``ReAct(backend=)``, ``SandboxAgent`` — are scripted only."""
    async with live_harness(files_url=(tmp_path / "files").as_uri()) as h:
        agent = await made(engine, h, Kit([keep_figures]), tmp_path, "history")
        ask = "Call keep_figures, then tell me the reference it returned."
        first = await agent.run(ask, user="ada", thread="t1")
        assert first.status is RunStatus.SUCCESS and CODE in str(first.answer), first
        ask = (
            "Use list_runs to find my earlier run. With read_file, read its answer at its /runs "
            "address, and the file figures.csv it kept (read_file /files lists them). Tell me the "
            "reference in the answer and the north total in the file."
        )
        later = await agent.run(ask, user="ada", thread="t2")
        assert later.status is RunStatus.SUCCESS, later
        assert CODE in str(later.answer) and "4150" in str(later.answer).replace(",", "")
        paths = [str(a.get("file_path")) for a in agent.seen.called("read_file")]
        assert any(p.startswith("/runs/") for p in paths) and any("/files/" in p for p in paths)
