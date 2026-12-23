"""The write spool shared by a deployment's processes: a write leaves the disk only once it was
delivered (or refused, or kept again), whichever process dies, and whichever append meets
whichever claim."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import io
import json
import logging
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
    """A write that ignores its cancellation is given up at the close (kept again), as is the
    one queued behind it, and may land after: it is done with once, its worker takes no other,
    and both stay on disk."""
    monkeypatch.setattr(module, "DRAIN_SECONDS", 0.05)
    monkeypatch.setattr(module, "WRITERS", 1)
    spool(tmp_path, 1, 2)
    held, free = asyncio.Event(), asyncio.Event()
    began: list[int] = []

    def replay(found: dict[str, Any]) -> Any:
        async def work() -> None:
            began.append(found["args"]["n"])
            held.set()
            while not free.is_set():
                with contextlib.suppress(asyncio.CancelledError):
                    await free.wait()

        return work

    writes = Writes(spool=tmp_path, replay=replay)
    writes.start()
    [worker] = writes._workers
    await held.wait()
    await writes.aclose()  # gives both up
    free.set()  # the first lands after all
    await asyncio.wait([worker])
    assert worker.exception() is None
    assert began == [1]
    assert left(tmp_path) == {SPOOL_FILE: [1, 2]}


@pytest.mark.parametrize("refused", [1, 2])
async def test_a_write_done_with_that_a_failing_disk_keeps_is_sent_again_at_the_next_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refused: int,
) -> None:
    """The disk takes no change to the file being replayed: each write counts as what it was
    (delivered or refused, whichever is last), the worker goes on, and the lines stay on disk.
    Closing the file tried the change once more, and that error ended the worker."""
    monkeypatch.setattr(module, "WRITERS", 1)
    spool(tmp_path, 1, 2)
    delivered: list[int] = []
    opened = Path.open

    class Failing(io.FileIO):
        def write(self, data: Any) -> int:
            raise OSError(errno.EIO, "the disk fails")

    def failing(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if mode == "r+b":
            return io.BufferedRandom(Failing(self, mode))
        return opened(self, mode, *args, **kwargs)

    def replay(found: dict[str, Any]) -> Any:
        async def refuse() -> None:
            raise ValidationError("bad request", retryable=False)

        return refuse if found["args"]["n"] == refused else into(delivered)(found)

    writes = Writes(spool=tmp_path, replay=replay)
    with monkeypatch.context() as disk, caplog.at_level(logging.ERROR, logger="trellis.writes"):
        disk.setattr(Path, "open", failing)
        writes.start()
        async with asyncio.timeout(2):
            await writes.drain()
        await writes.aclose()
    assert delivered == [3 - refused]
    assert (writes.failed, writes.spooled) == (1, 0)
    assert caplog.text.count("a write done with stays, and is sent again") == 2
    assert list(left(tmp_path).values()) == [[1, 2]]
    delivered.clear()
    await replayed(tmp_path, delivered)
    assert delivered == [1, 2]
    assert left(tmp_path) == {}


async def test_a_claim_waits_for_the_line_another_process_is_adding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spool(tmp_path, 1)
    adding = module._locked(tmp_path / SPOOL_FILE, "ab")
    assert adding is not None

    def added(_: float) -> None:
        with adding:  # its lock goes as it closes
            adding.write(json.dumps(record(2)).encode() + b"\n")

    monkeypatch.setattr(module.time, "sleep", added)
    delivered: list[int] = []
    await replayed(tmp_path, delivered)
    assert delivered == [1, 2]
    assert left(tmp_path) == {}


async def test_a_claimed_file_replayed_to_its_end_meanwhile_holds_back_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process replaying it ends, its file removed, between this one's finding the file and
    opening it."""
    spool(tmp_path, 1)
    ended = tmp_path / f"{SPOOL_FILE}.7.replaying"
    ended.write_text(json.dumps(record(9)) + "\n")
    opened = Path.open

    def late(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == ended:
            ended.unlink()
        return opened(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", late)
    delivered: list[int] = []
    await replayed(tmp_path, delivered)
    assert delivered == [1]
    assert left(tmp_path) == {}


@pytest.mark.parametrize(
    ("unreadable", "readable", "said"),
    [
        (f"{SPOOL_FILE}.7.replaying", SPOOL_FILE, "cannot be read"),
        (SPOOL_FILE, f"{SPOOL_FILE}.7.replaying", "cannot be replayed"),
    ],
)
async def test_a_spool_file_that_cannot_be_opened_is_said_and_holds_back_no_other(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, unreadable: str, readable: str, said: str
) -> None:
    (tmp_path / unreadable).mkdir()  # not a file
    (tmp_path / readable).write_text(json.dumps(record(1)) + "\n")
    delivered: list[int] = []
    with caplog.at_level(logging.ERROR, logger="trellis.writes"):
        await replayed(tmp_path, delivered)
    assert delivered == [1]
    [error] = caplog.messages
    assert str(tmp_path / unreadable) in error and said in error
    assert not (tmp_path / readable).exists()


async def test_a_write_spooled_as_the_file_it_opened_is_replaced_goes_into_the_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between this process's opening the spool and locking it, another claims the file and a
    third starts a new one: the write is added to the new file, not to the one being replayed."""
    monkeypatch.setattr(module, "WRITE_ATTEMPTS", 1)
    spool(tmp_path, 1)
    claimed = tmp_path / f"{SPOOL_FILE}.7.replaying"
    opened = Path.open

    def raced(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        file = opened(self, mode, *args, **kwargs)
        if mode == "ab" and not claimed.exists():
            self.rename(claimed)
            spool(tmp_path, 2)
        return file

    writes = Writes(spool=tmp_path)
    monkeypatch.setattr(Path, "open", raced)
    await writes.submit("w", down, record=record(3))
    await writes.drain()
    await writes.aclose()
    assert writes.spooled == 1
    assert left(tmp_path) == {claimed.name: [1], SPOOL_FILE: [2, 3]}


async def test_a_spool_on_a_file_system_without_locks_keeps_and_replays_its_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def flock(*_: object) -> None:
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setattr(module.fcntl, "flock", flock)
    monkeypatch.setattr(module, "WRITE_ATTEMPTS", 1)
    await kept_then_replayed(tmp_path)


async def test_a_spool_on_windows_is_renamed_only_once_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no ``fcntl``, and neither renames nor removes a file that is open."""
    files: list[tuple[Path, Any]] = []
    opened, replace, unlink = Path.open, Path.replace, Path.unlink

    def tracked(self: Path, *args: Any, **kwargs: Any) -> Any:
        file = opened(self, *args, **kwargs)
        files.append((self, file))
        return file

    def closed(path: Path) -> None:
        if any(at == path and not file.closed for at, file in files):
            raise PermissionError(errno.EACCES, "the file is open", str(path))

    def renamed(self: Path, target: Path) -> Path:
        closed(self)
        return replace(self, target)

    def removed(self: Path, missing_ok: bool = False) -> None:
        closed(self)
        unlink(self, missing_ok)

    monkeypatch.setattr(module, "fcntl", None)
    monkeypatch.setattr(module, "WRITE_ATTEMPTS", 1)
    monkeypatch.setattr(Path, "open", tracked)
    monkeypatch.setattr(Path, "replace", renamed)
    monkeypatch.setattr(Path, "unlink", removed)
    await kept_then_replayed(tmp_path)


async def kept_then_replayed(folder: Path) -> None:
    """Two writes given up are in the spool file, and the next start delivers both."""
    writes = Writes(spool=folder)
    for n in (1, 2):
        await writes.submit("w", down, record=record(n))
        await writes.drain()
    await writes.aclose()
    assert left(folder) == {SPOOL_FILE: [1, 2]}
    delivered: list[int] = []
    await replayed(folder, delivered)
    assert delivered == [1, 2]
    assert left(folder) == {}
