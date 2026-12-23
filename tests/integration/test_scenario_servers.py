"""The scenarios' server process (``tests/scenarios/serve.py``) on this machine alone, no
service: what it keeps of its chats is kept in its test's own folder."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from tests.scenarios.brains import parse, token
from tests.scenarios.kit import Served, free_port
from tests.support.invariants import left_in
from trellis.harness.agui.sse import decode
from trellis.harness.sandbox import CONVERSATION


@pytest.mark.parametrize("servers", [1, 2])
async def test_a_servers_chat_folder_is_in_the_tests_own_folder(
    servers: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code works in its conversation's own folder, kept past the turn (for days, until
    the chat is idle) and found by every server of the machine: a test's servers share one place
    for them, in the test's folder. Left in the temporary folder, INV-9 found it."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp))
    for service in ("MEMORY_URL", "RUNS_URL"):
        monkeypatch.delenv(service, raising=False)
    made = tmp_path / "test"
    for n in range(servers):
        port = free_port()
        agents = [{"adapter": "claude_agent_sdk", "id": "chatty"}]
        spec = {"mode": "agui", "port": port, "agents": agents}
        served = await Served(spec, made, f"s{n}").started()
        try:
            said = {"id": f"m{n}", "role": "user", "content": f"{token('c', n)} hi"}
            async with httpx.AsyncClient(timeout=60) as c:
                answered = await c.post(
                    f"http://127.0.0.1:{port}/agui/chatty/run",
                    headers={"x-user": "ada"},
                    json={"threadId": "t", "messages": [said]},
                )
        finally:
            served.stop()
        finished = decode(answered.text)[-1][1]
        assert finished.get("outcome") == {"type": "success"}, served.log.read_text()[-2000:]
        assert parse(finished["result"]).mine == token("c", n)
    assert left_in(temp, set(), str(made)) == []
    assert len([p for p in made.rglob(f"{CONVERSATION}*") if p.is_dir()]) == 1  # the one chat's
