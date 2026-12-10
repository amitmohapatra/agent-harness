"""The harness's readers of a kept result (``read_file``, ``query_result``), which the harness
answers itself, are decided by the run's tool hooks as every call is: ``before_tool`` may deny
one (the model reads why), and ``after_tool`` sees it ran."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain.agents import create_agent

from tests.integration.test_cli_told_paths import TOOLS, claude, kimi, opening, script
from tests.integration.test_hooks_seen_once import Broken, Recorder, paired
from tests.integration.test_large_data import KEPT, QUESTIONS, inventory
from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from trellis import Harness, ReAct, middleware
from trellis.contracts import RunStatus

pytestmark = [pytest.mark.usefixtures("writes_unasked")]


READERS = {
    "read_file": {"file_path": KEPT, "offset": 0, "limit": 3},
    "query_result": {"file_path": KEPT, "sql": QUESTIONS[0][1]},
}


def readers_graph(builder: str, model: Any) -> Any:
    if builder == "react":
        return ReAct("s", model)
    return create_agent(model, middleware=middleware())


@pytest.mark.parametrize("builder", ["react", "create_agent"])
@pytest.mark.parametrize("reader", READERS)
async def test_a_reader_of_a_kept_result_has_both_hooks(
    harness: Harness, builder: str, reader: str
) -> None:
    hooks = Recorder()
    model = ScriptedChatModel(turns=[("inventory", {}), (reader, READERS[reader]), "done"])
    agent = arm(harness.wrap(readers_graph(builder, model), id="r", hooks=[hooks]), [inventory])
    done = await agent.run("count", user="u", thread="t")
    assert done.status is RunStatus.SUCCESS and done.answer == "done", done.error
    assert paired(hooks.seen, reader) == ["before", "after"]


@pytest.mark.parametrize("reader", READERS)
async def test_a_hook_denies_a_readers_call(harness: Harness, reader: str) -> None:
    hooks = Recorder(refuse=reader)
    model = ScriptedChatModel(turns=[("inventory", {}), (reader, READERS[reader]), "done"])
    agent = arm(harness.wrap(ReAct("s", model), id="r", hooks=[hooks]), [inventory])
    done = await agent.run("count", user="u", thread="t")
    assert done.status is RunStatus.SUCCESS, done.error
    said = str(model.seen[-1][-1].content)
    assert "not that" in said, said  # the denial is what the model read
    assert paired(hooks.seen, reader) == ["before"]  # denied: never answered


@pytest.mark.parametrize("adapter", ["claude", "kimi"])
async def test_a_clis_call_of_a_reader_has_both_hooks(
    harness: Harness, adapter: str, tmp_path: Path
) -> None:
    """A CLI's ``read_file`` (the harness's, over MCP) is decided by the same hooks."""
    step, shows = opening("read_file", "note")
    build = claude if adapter == "claude" else kimi
    hooks = Recorder()
    agent = arm(harness.wrap(build(tmp_path, script("note", step)), id="opens", hooks=[hooks]),
                TOOLS["note"])  # fmt: skip
    done = await agent.run("look", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert shows in (done.answer or "")
    assert paired(hooks.seen, "read_file") == ["before", "after"]


async def test_an_after_tool_that_raises_on_a_reader_fails_that_call(harness: Harness) -> None:
    hooks = Broken("read_file")
    model = ScriptedChatModel(turns=[("inventory", {}), ("read_file", READERS["read_file"]), "ok"])
    agent = arm(harness.wrap(ReAct("s", model), id="r", hooks=[hooks]), [inventory])
    done = await agent.run("count", user="u", thread="t")
    assert done.status is RunStatus.SUCCESS, done.error
    said = str(model.seen[-1][-1].content)
    assert said == "read_file failed: hook broke", said  # what the model read of the call
    assert [(stage, str(error)) for stage, error in hooks.errors] == [("tool", "hook broke")]
