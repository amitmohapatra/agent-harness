"""Kimi Code itself (the pinned ``kimi``, against the scripted local endpoint: no model, a
dummy key) on two paths the scripted ACP agent only stood in for: its own ``Read`` paging the
file the harness told it a long result is at, with no sandbox (finding D1), and the turn after
one a new message interrupted (finding N7), judged by Kimi's own session ids."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.arm import arm
from tests.support.kimi import (
    PlannedEndpoint,
    kimi_home_of,
    kimi_target,
    needs_kimi,
    result_text,
)
from trellis import Harness, tool
from trellis.contracts import RunStatus

pytestmark = [needs_kimi, pytest.mark.host_execution]

#: a result over every cut (the harness's, Kimi's): its stub names the file it is kept in
LONG: Final = "\n".join(f"row {n}" for n in range(1, 30_001))


@tool(side_effects="read")
def dump() -> str:
    """Dump every row."""
    return LONG


def _told(body: dict[str, Any]) -> list[str]:
    return [result_text(m.get("content")) for m in body["messages"] if m["role"] == "tool"]


async def test_kimis_own_read_pages_the_told_file_with_no_sandbox(
    harness: Harness, tmp_path: Path
) -> None:
    """D1 on Kimi itself: the harness keeps ``dump``'s long result as a file in the folder Kimi
    works in and tells its model the path; Kimi's own ``Read`` (no sandbox: this machine) at a
    line, two lines of it — a page, not the whole file."""
    paths: list[str] = []

    def turns(body: dict[str, Any]) -> Any:
        told = _told(body)
        if not told:
            return ("dump", {})
        found = re.search(r"at this path: (\S+)", told[0])
        if len(told) == 1 and found is not None:
            paths.append(found[1])
            return ("Read", {"path": found[1], "line_offset": 15000, "n_lines": 2})
        return "read: " + told[-1][-300:]

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        agent = arm(harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-pages"), [dump])
        result = await agent.run("look", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert paths and paths[0].startswith(str(tmp_path / "kimi-work")), paths
    rows = re.findall(r"\brow \d+\b", str(result.answer))
    assert rows == ["row 15000", "row 15001"], result.answer


def _sessions(home: Path) -> set[str]:
    """The ids of the sessions Kimi keeps in its ``home`` (``sessions/<workspace>/<id>``)."""
    return {path.name for path in home.glob("sessions/*/*") if (path / "agents").is_dir()}


async def test_kimis_turn_after_an_interrupted_one_is_judged_by_its_session_ids(
    harness: Harness, tmp_path: Path
) -> None:
    """N7 on Kimi itself: a turn of a conversation waits on its model; a new message that
    interrupts it cancels the run (``mode="interrupt"``) and is answered. Pinned as observed on
    Kimi 2.8.1, by its session ids: the answer comes in the session the cancelled turn was in
    (one session in Kimi's home: it is resumed), the second turn's request holding the first
    message — where the scripted ACP agent (``tests/unit/test_native_layers.py``) starts a new
    session told the first turn was cancelled."""
    first_said = "Look it up."

    def stall(body: dict[str, Any]) -> float:
        said = " ".join(str(m.get("content")) for m in body["messages"] if m["role"] == "user")
        return 20.0 if "Also say hello." not in said else 0.0

    async with PlannedEndpoint(stall=stall).serving() as endpoint:
        endpoint.plan = []
        agent = harness.wrap(kimi_target(endpoint, tmp_path), id="kimi-interrupted")
        first = asyncio.create_task(agent.run(first_said, user="u1", thread="t"))
        for _ in range(200):  # until Kimi's request for the first turn is at the model
            if endpoint.requests or endpoint.arrived:
                break
            await asyncio.sleep(0.1)
        second = await agent.run("Also say hello.", user="u1", thread="t", mode="interrupt")
        cancelled = await first
    assert cancelled.status is RunStatus.CANCELLED, cancelled.status
    assert second.status is RunStatus.SUCCESS, second.error
    sessions = _sessions(tmp_path / "kimi-home") | _sessions(kimi_home_of("u1"))
    assert len(sessions) == 1, sessions  # the cancelled turn's session, resumed
    said = [_users(body) for _, body in endpoint.arrived]
    [answered] = [s for s in said if "Also say hello." in s]  # the second turn's request
    assert first_said in answered, answered[-1_000:]  # the session's history holds the first


def _users(body: dict[str, Any]) -> str:
    return " ".join(str(m.get("content")) for m in body["messages"] if m["role"] == "user")
