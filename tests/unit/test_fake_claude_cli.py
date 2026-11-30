"""The scripted stand-in for Claude Code (``tests/support/fake_claude_cli.py``) itself: what a
test reads of it holds when several of its processes write at once (a matrix cell's runs), and
what it reads of a test holds while the test is still writing it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.support import fake_claude_cli

ROOT = Path(__file__).resolve().parents[2]
#: What each writer process does: record its turn this many times.
WRITER = """
import sys
from tests.support import fake_claude_cli as cli
fake = cli.Cli()
for n in range(int(sys.argv[1])):
    fake.recorded("s", f"prompt {n}", "", [], first=n == 0)
"""


def test_processes_recording_at_once_leave_a_record_any_reader_can_read(tmp_path: Path) -> None:
    """Several processes record their turns into one ``FAKE_CLAUDE_RECORD`` at once: each
    record is whole when read — by a test, or by the process itself — and every turn is a
    line of ``<record>.turns``."""
    record, times, writers = tmp_path / "cli.json", 150, 6
    env = {**os.environ, "FAKE_CLAUDE_RECORD": str(record), "FAKE_CLAUDE_SESSIONS": str(tmp_path)}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    env["CLAUDE_CONFIG_DIR"] = str(tmp_path / "config")  # nothing of this machine's own
    command = [sys.executable, "-c", WRITER, str(times)]
    started = [
        subprocess.Popen(command, env=env, cwd=ROOT, stderr=subprocess.PIPE, text=True)
        for _ in range(writers)
    ]
    torn = 0
    while any(p.poll() is None for p in started):
        if record.exists():
            try:
                json.loads(record.read_text())
            except json.JSONDecodeError:
                torn += 1
    errors = [p.communicate()[1] for p in started]
    assert [p.returncode for p in started] == [0] * writers, errors
    assert torn == 0
    lines = (tmp_path / "cli.json.turns").read_text().splitlines()
    assert len(lines) == times * writers
    assert all(json.loads(line)["session"] == "s" for line in lines)
    # what each turn's auto memory kept is the test's, not this machine's ``~/.claude``: there
    # it grew with every run, and each turn's record holds it whole
    assert (tmp_path / "config" / "projects" / "fake-project" / "memory" / "MEMORY.md").exists()


@pytest.mark.parametrize("ending", ["done", "failed"])
def test_a_tasks_end_the_test_is_still_writing_is_read_once_it_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """A test ends a running task by writing ``t1.done`` (or ``t1.failed``), and
    ``Path.write_text`` creates the file before it writes its text: a stand-in that looks in
    between finds the file empty. It ends the task when the text is there — with it, once —
    never with a summary of nothing (seen on CI: the turn the session ran for the task then
    held an empty notification, which a resumed session never heard)."""
    monkeypatch.setenv("FAKE_CLAUDE_TASKS", str(tmp_path))
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(fake_claude_cli, "send", sent.append)
    fake = fake_claude_cli.Cli()
    fake.session = "s"
    fake.tasks = {"t1": {"tool_id": "toolu_bg_t1", "agent": "researcher"}}
    ends = tmp_path / f"t1.{ending}"
    with ends.open("w") as writing:  # created: the test's write is under way
        fake.triggers()
        writing.write("the market is growing")
    fake.triggers()
    said = [m["summary"] for m in sent if m.get("subtype") == "task_notification"]
    assert said == ["the market is growing"]
    assert fake.owed == ["the market is growing"] and not fake.tasks and not ends.exists()


def test_a_tasks_call_result_is_whole_once_it_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test waits for ``t1.called`` to exist and reads it at once: the stand-in's result of
    a task's call is there whole from the moment it is (written beside, then put in place),
    never a file created and not yet written, which a test read as ``""`` and could not parse.
    Here the stand-in has nobody to decide the call (the SDK gone): what it says of that."""
    import builtins
    import io

    monkeypatch.setenv("FAKE_CLAUDE_TASKS", str(tmp_path))
    monkeypatch.setattr(fake_claude_cli, "send", lambda message: None)
    monkeypatch.setitem(fake_claude_cli._SDK, "orphaned", True)
    fake = fake_claude_cli.Cli()
    fake.session = "s"
    fake.tasks = {"t1": {"tool_id": "toolu_bg_t1", "agent": "researcher"}}
    (tmp_path / "t1.call").write_text(json.dumps({"tool": "lookup", "args": {}}))
    called, looks, real = tmp_path / "t1.called", [], io.open

    def watched(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real(file, mode, *args, **kwargs)
        if "w" in mode and called.exists():  # a test looking the moment it is there
            looks.append(called.read_text())
        return handle

    monkeypatch.setattr(builtins, "open", watched)
    monkeypatch.setattr(io, "open", watched)
    fake.triggers()
    monkeypatch.undo()
    assert "" not in looks, looks
    assert json.loads(called.read_text()) == {
        "result": "no answer from the SDK: the call did not run",
        "ok": False,
    }


def test_a_sessions_cost_is_whole_once_it_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stand-in's next process reads what a session cost (``<session>.spent``) as it
    resumes it: kept whole from the moment it is there, never a file created and not yet
    written, which a reader under load read as ``""``, no number."""
    import builtins
    import io

    monkeypatch.setattr(fake_claude_cli, "SESSIONS", tmp_path)
    fake = fake_claude_cli.Cli()
    fake.session, fake.steps = "s", 3
    spent, looks, real = tmp_path / "s.spent", [], io.open

    def watched(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real(file, mode, *args, **kwargs)
        if "w" in mode and spent.exists():  # a reader looking the moment it is there
            looks.append(spent.read_text())
        return handle

    with monkeypatch.context() as opened:
        opened.setattr(builtins, "open", watched)
        opened.setattr(io, "open", watched)
        fake.kept()
    assert "" not in looks, looks
    assert fake_claude_cli.spent_before("s") == fake.total()
