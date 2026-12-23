"""The write spool shared by a deployment's processes: a write leaves the disk only once it was
delivered (or refused, or kept again), whichever process dies, and whichever append meets
whichever claim."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from trellis.harness import writes as module
from trellis.harness.writes import SPOOL_FILE, Writes


@pytest.fixture(autouse=True)
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "WRITE_BACKOFF_SECONDS", 0.0)


def record(n: int) -> dict[str, Any]:
    return {"op": "x", "scope": {}, "args": {"n": n}}


def into(delivered: list[int]) -> Any:
    """A replay that lists the ``n`` of each write it delivers."""

    def replay(found: dict[str, Any]) -> Any:
        async def work() -> None:
            delivered.append(found["args"]["n"])

        return work

    return replay


async def down() -> None:
    raise ConnectionError("memory is down")


async def test_a_write_spooled_as_another_process_claims_the_spool_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rolling deploy: the new process claims the spool between the old one's opening it and
    its writing to it. The line went into the file the new one had read and removed."""
    (tmp_path / SPOOL_FILE).write_text(json.dumps(record(1)) + "\n")
    delivered: list[int] = []
    claimer = Writes(spool=tmp_path, replay=into(delivered))
    opened = Path.open

    def raced(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        file = opened(self, mode, *args, **kwargs)
        if mode.startswith("a"):
            monkeypatch.undo()
            claimer.start()
        return file

    monkeypatch.setattr(module, "WRITE_ATTEMPTS", 1)
    old = Writes(spool=tmp_path)
    monkeypatch.setattr(Path, "open", raced)
    await old.submit("w", down, record=record(2))
    await old.drain()
    await claimer.drain()
    assert old.spooled == 1
    later = Writes(spool=tmp_path, replay=into(delivered))
    later.start()
    await later.drain()
    assert delivered == [1, 2]
    for writes in (old, claimer, later):
        await writes.aclose()


#: A process that keeps ``count`` writes in the spool, one after the other.
APPENDS = """
import sys
from trellis.harness.writes import Writes, _Item
folder, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
writes = Writes(spool=folder)
for n in range(first, first + count):
    item = _Item("w", None, None, {"op": "x", "scope": {}, "args": {"n": n}})
    assert writes._kept(item)
"""


def process(code: str, *args: object) -> subprocess.Popen[str]:
    command = [sys.executable, "-c", code, *map(str, args)]
    return subprocess.Popen(command, stdout=subprocess.PIPE, text=True)


async def test_no_write_is_lost_between_processes_that_spool_and_one_that_claims(
    tmp_path: Path,
) -> None:
    each = 3000
    spooling = [process(APPENDS, tmp_path, n * each, each) for n in range(2)]
    delivered: list[int] = []

    async def claimed() -> None:
        writes = Writes(spool=tmp_path, replay=into(delivered))
        writes.start()
        await writes.drain()
        await writes.aclose()

    while any(p.poll() is None for p in spooling):
        await claimed()
        await asyncio.sleep(0.002)
    await claimed()
    assert [p.wait() for p in spooling] == [0, 0]
    assert sorted(delivered) == list(range(2 * each))
