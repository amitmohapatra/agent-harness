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
