"""What reads an earlier run on each arm: a later run of the user's, in another chat, reads its
answer at ``/runs/<run>/answer`` and the file it kept at ``/files/<chat>/<run>/<name>``, and which
tool did it (:data:`READER`). On every arm the model's tool is called ``read_file`` — the
harness's own, or, where Deep Agents' file tools bring one of that name (``ReAct``'s too), theirs,
whose call of such a path the harness answers. A CLI that opens kept results with its own file
tool (``Adapter.opens_files``) is offered the harness's all the same: no file on this machine
holds these. (What each address holds: ``test_run_history.py``.) Scripted; no model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final, Literal

import pytest

from tests.integration.test_run_history import agent_of, settings
from tests.integration.test_weekly_skill_compare import ARMS, WEEK1, replan
from tests.support.adapters import BUILDERS
from tests.support.kimi import needs_kimi
from tests.support.planned import Call
from trellis import Harness
from trellis.contracts import RunStatus, ToolStatus
from trellis.harness import trail
from trellis.harness.middleware import own_reader
from trellis.harness.tools.results import READ_FILE

Reader = Literal["harness", "framework's name", None]
#: Whose ``read_file`` each arm's model calls; ``None``: none is offered (a function's code is
#: given its tools alone, so its call ends the run; a graph built by hand has the tools it binds: ``h.harness_tools()``
#: binds it, the arm after).
READER: Final[dict[str, Reader]] = {
    "function": None,
    "graph": None,
    "graph-harness-tools": "harness",
    "langgraph": "harness",
    "middleware": "harness",
    "react": "framework's name",
    "react_deep": "framework's name",
    "deepagents": "framework's name",
    "openai_agents": "harness",
    "openai-sandbox": "harness",
    "claude_agent_sdk": "harness",
    "kimi": "harness",
}


def test_every_arm_is_in_the_table() -> None:
    assert set(READER) == {*ARMS, "function", "graph-harness-tools"}


def _graphs_own(target: Any) -> bool:
    """Whether ``target``'s tool node has a ``read_file`` that is not the harness's."""
    node = getattr(target, "nodes", {}).get("tools")
    tool = None if node is None else node.bound.tools_by_name.get(READ_FILE)
    return tool is not None and not own_reader(tool)


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=needs_kimi) if n == "kimi" else n for n in READER]
)
async def test_a_later_run_reads_an_earlier_runs_answer_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from tests.integration import test_run_history as history

    async def with_readers(*args: Any, **more: Any) -> Any:
        return await BUILDERS["graph"](*args, **more, harness_tools=True)  # type: ignore[call-arg]

    monkeypatch.chdir(tmp_path)  # a CLI given no folder works in this process's
    more = {"function": BUILDERS["function"], "graph-harness-tools": with_readers}
    monkeypatch.setattr(history, "ARMS", {**ARMS, **more})
    history.DATA["now"] = WEEK1
    seen: list[Any] = []
    plan: list[Call] = []
    keep: list[Call] = [("keep_files", {"name": "figures.csv"})]

    async def turn(calls: list[Call], thread: str) -> Any:
        replan(target, seen, plan, calls, chat=False)
        if name == "function":
            plan[:] = calls
        done = await agent.run("go on", user="ada", thread=thread)
        record = await h.runs.get(done.run_id)
        kept = None if record is None else await trail.read(h.runs.artifacts, record)
        return done, (kept or {}).get("steps", [])

    async with Harness(config=settings(tmp_path)) as h:
        target, agent = await agent_of(h, name, tmp_path, seen, plan)
        first, _ = await turn(keep, "first")
        assert first.status is RunStatus.SUCCESS, first.error
        [file] = [f for f in await h.files.files("default/ada") if f[1] == "figures.csv"]
        paths = [f"/runs/{first.run_id}/answer", f"/files/{file[0].split('/', 2)[2]}/figures.csv"]
        reads: list[Call] = [(READ_FILE, {"file_path": path}) for path in paths]
        later, steps = await turn([("list_runs", {}), *reads], "second")
    read = [s for s in steps if s["tool"] == READ_FILE]
    if READER[name] is None:
        assert all(s["error_class"] == "ToolNotFoundError" for s in read)
        assert later.error is None or "no tool 'read_file'" in later.error.message
        assert (later.status is RunStatus.SUCCESS) is (name == "graph")
        return
    assert later.status is RunStatus.SUCCESS, later.error
    assert [s["status"] for s in read] == [ToolStatus.OK, ToolStatus.OK], read
    assert str(first.answer).splitlines()[0] in read[0]["output"]
    assert "north,120" in read[1]["output"]
    assert _graphs_own(target) is (READER[name] == "framework's name")
