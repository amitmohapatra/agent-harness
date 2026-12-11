"""The run's tool hooks see every call once, whoever runs it: a built-in its framework runs
itself, decided when its framework asks about it (Claude Code's, Kimi Code's), has its
``after_tool`` as it had its ``before_tool``; one that raises fails that call, which ran, not
the run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.integration.test_every_call_decided import cli
from trellis import Deny, Harness, Hooks
from trellis.contracts import RunStatus

pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]


class Recorder(Hooks):
    """The tool hooks, as they fire; ``refuse``: a tool whose calls ``before_tool`` denies."""

    def __init__(self, refuse: str | None = None) -> None:
        self.seen: list[tuple[str, str]] = []
        self.refuse = refuse

    async def before_tool(self, call: Any) -> Any:
        self.seen.append(("before", call.tool))
        return Deny("not that") if call.tool == self.refuse else None

    async def after_tool(self, call: Any, outcome: Any) -> Any:
        self.seen.append(("after", call.tool))
        return outcome


def paired(seen: list[tuple[str, str]], tool: str) -> list[str]:
    return [kind for kind, name in seen if name == tool]


@pytest.mark.parametrize("adapter", ["claude", "kimi"])
async def test_a_built_in_its_framework_asks_about_has_both_hooks(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    hooks = Recorder()
    target = cli(harness, adapter, tmp_path, [("Write", {"file_path": "n.txt", "content": "a"})]
                 if adapter == "claude" else [("Write", {"path": "n.txt", "content": "a"})], [])  # fmt: skip
    agent = harness.wrap(target, id="w", hooks=[hooks])
    done = await agent.run("write it", user="u", thread="t")
    assert done.status is RunStatus.SUCCESS, done.error
    assert paired(hooks.seen, "Write") == ["before", "after"]


class Broken(Recorder):
    """An ``after_tool`` hook that raises on tool ``on``'s calls; the ``on_error`` hooks'
    errors kept."""

    def __init__(self, on: str) -> None:
        super().__init__()
        self.on = on
        self.errors: list[tuple[str, Exception]] = []

    async def after_tool(self, call: Any, outcome: Any) -> Any:
        if call.tool == self.on:
            raise RuntimeError("hook broke")
        return outcome

    async def on_error(self, stage: Any, error: Exception) -> None:
        self.errors.append((stage, error))


@pytest.mark.parametrize("adapter", ["claude", "kimi"])
async def test_an_after_tool_that_raises_on_a_built_in_fails_the_call_not_the_run(
    harness: Harness, adapter: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hooks = Broken("Write")
    target = cli(harness, adapter, tmp_path, [("Write", {"file_path": "n.txt", "content": "a"})]
                 if adapter == "claude" else [("Write", {"path": "n.txt", "content": "a"})], [])  # fmt: skip
    agent = harness.wrap(target, id="w", hooks=[hooks])
    done = await agent.run("write it", user="u", thread="t")
    assert done.status is RunStatus.SUCCESS, done.error  # it ran: its framework has its result
    assert [(stage, str(error)) for stage, error in hooks.errors] == [("tool", "hook broke")]
    said = [r.getMessage() for r in caplog.records if "after_tool hook raised" in r.getMessage()]
    assert len(said) == 1 and "Write" in said[0] and done.run_id in said[0], said


def asked(adapter: str, tmp: Path) -> Any:
    """``adapter``'s scripted CLI, its model asking with its own question tool, then done."""
    import json
    import sys

    from claude_agent_sdk import ClaudeAgentOptions

    from tests.integration.test_every_call_decided import ACP_AGENT
    from tests.support.adapters import CLI
    from trellis.harness.adapters.acp import KIMI, ACPAgent

    work = tmp / "work"
    work.mkdir(exist_ok=True)
    if adapter == "claude":
        question = {"question": "Which one?", "options": [{"label": "a"}, {"label": "b"}]}
        steps = [{"builtin": "AskUserQuestion", "args": {"questions": [question]}},
                 {"text": "Done."}]  # fmt: skip
        env = {"FAKE_CLAUDE_SCRIPT": json.dumps(steps), "FAKE_CLAUDE_RECORD": str(tmp / "c.json"),
               "FAKE_CLAUDE_SESSIONS": str(tmp),
               "FAKE_CLAUDE_BUILTINS": str(tmp / "b.jsonl")}  # fmt: skip
        return ClaudeAgentOptions(cli_path=CLI, cwd=str(work), env=env)
    steps = [{"question": "Which one?", "options": ["a", "b"]}, {"text": "Done."}]
    env = {"FAKE_ACP_SCRIPT": json.dumps(steps), "FAKE_ACP_RECORD": str(tmp / "record.json"),
           "KIMI_CODE_HOME": str(tmp / "home")}  # fmt: skip
    return ACPAgent(command=(sys.executable, ACP_AGENT), env=env, cwd=str(work), profile=KIMI)


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ["claude", "kimi"])
async def test_a_framework_own_question_is_decided_once_across_its_pause(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """Claude's and Kimi's ``AskUserQuestion`` is a call as any: its ``before_tool`` once —
    not again when the resumed session makes it again — and its ``after_tool`` once."""
    hooks = Recorder()
    agent = harness.wrap(asked(adapter, tmp_path), id="q", hooks=[hooks])
    paused = await agent.run("pick", user="u", thread="t")
    assert paused.interrupt is not None, paused
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="b", reviewer="u")
    assert done.status is RunStatus.SUCCESS, done
    assert paired(hooks.seen, "AskUserQuestion") == ["before", "after"], hooks.seen


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("adapter", ["claude", "kimi"])
async def test_a_framework_own_question_a_hook_denies_is_not_asked(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """A ``before_tool`` that denies the question: nobody is asked, the model reads why."""
    hooks = Recorder(refuse="AskUserQuestion")
    agent = harness.wrap(asked(adapter, tmp_path), id="q", hooks=[hooks])
    done = await agent.run("pick", user="u", thread="t")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert paired(hooks.seen, "AskUserQuestion")[0] == "before", hooks.seen
