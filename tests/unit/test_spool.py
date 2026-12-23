"""The write spool shared by a deployment's processes: a write leaves the disk only once it was
delivered (or refused, or kept again), whichever process dies, and whichever append meets
whichever claim."""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from trellis.harness import writes as module
from trellis.harness.writes import SPOOL_FILE, Writes
from trellis.memory.errors import ValidationError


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


#: A process that starts, delivers the first write it replays, and waits on the second.
REPLAYS = """
import asyncio, sys
from trellis.harness import writes as module
module.WRITERS = 1

def replay(record):
    async def work():
        n = record["args"]["n"]
        if n > 1:
            print("waits", flush=True)
            await asyncio.Event().wait()
    return work

async def main():
    module.Writes(spool=sys.argv[1], replay=replay).start()
    await asyncio.Event().wait()

asyncio.run(main())
"""


async def replayed(folder: Path, delivered: list[int]) -> None:
    writes = Writes(spool=folder, replay=into(delivered))
    writes.start()
    await writes.drain()
    await writes.aclose()


def spool(folder: Path, *numbers: int) -> None:
    (folder / SPOOL_FILE).write_text("".join(json.dumps(record(n)) + "\n" for n in numbers))


def left(folder: Path) -> dict[str, list[int]]:
    """The writes on disk, by file."""
    return {
        path.name: [json.loads(x)["args"]["n"] for x in path.read_text().split("\n") if x.strip()]
        for path in folder.iterdir()
    }


async def test_a_process_killed_during_a_replay_loses_none_of_it(tmp_path: Path) -> None:
    """The spool was removed before its writes were delivered: a process killed meanwhile took
    them with it. The next start delivers those left — not the one delivered already — and one
    that starts while the replaying process lives leaves them to it."""
    spool(tmp_path, 1, 2, 3)
    replaying = process(REPLAYS, tmp_path)
    delivered: list[int] = []
    try:
        assert replaying.stdout is not None
        assert replaying.stdout.readline() == "waits\n"
        await replayed(tmp_path, delivered)
        assert delivered == []
    finally:
        replaying.kill()
        replaying.communicate()
    await replayed(tmp_path, delivered)
    assert delivered == [2, 3]
    assert left(tmp_path) == {}


async def test_a_replayed_write_given_up_again_is_kept_and_a_refused_one_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One the spool file cannot take stays where it was: on disk all the same."""
    monkeypatch.setattr(module, "WRITE_ATTEMPTS", 1)
    spool(tmp_path, 1, 2)

    def replay(found: dict[str, Any]) -> Any:
        async def refused() -> None:
            raise ValidationError("bad request", retryable=False)

        return refused if found["args"]["n"] == 1 else down

    writes = Writes(spool=tmp_path, replay=replay)
    writes.start()
    await writes.drain()
    await writes.aclose()
    assert (writes.failed, writes.spooled) == (1, 1)
    assert left(tmp_path) == {SPOOL_FILE: [2]}

    blocked = Writes(spool=tmp_path, replay=replay)
    blocked.start()
    (tmp_path / SPOOL_FILE).mkdir()  # nothing can be added to it
    await blocked.drain()
    await blocked.aclose()
    assert (blocked.failed, blocked.spooled) == (0, 1)
    (tmp_path / SPOOL_FILE).rmdir()
    delivered: list[int] = []
    await replayed(tmp_path, delivered)
    assert delivered == [2]


async def test_a_replayed_write_left_behind_that_lands_later_takes_no_other_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that ignores its cancellation is given up at the close (kept again), and may
    land after: it is done with once, and the one still under way stays on disk."""
    monkeypatch.setattr(module, "DRAIN_SECONDS", 0.05)
    monkeypatch.setattr(module, "WRITERS", 1)
    spool(tmp_path, 1, 2)
    held, free, second = asyncio.Event(), asyncio.Event(), asyncio.Event()

    def replay(found: dict[str, Any]) -> Any:
        async def work() -> None:
            if found["args"]["n"] == 2:
                second.set()
                await asyncio.Event().wait()
            held.set()
            while not free.is_set():
                with contextlib.suppress(asyncio.CancelledError):
                    await free.wait()

        return work

    writes = Writes(spool=tmp_path, replay=replay)
    writes.start()
    [worker] = writes._workers
    await held.wait()
    await writes.aclose()  # gives the first up
    free.set()  # it lands after all, and its worker goes on to the second
    await second.wait()
    assert sorted(n for kept in left(tmp_path).values() for n in kept) == [1, 2]
    worker.cancel()
    await asyncio.wait([worker])
