"""The typed tables ``query_result`` keeps as Parquet (``tools.query.Typed``): a text loaded
again — a later query, turn or past result — reads its tables from there, and every answer is
the one its text gives parsed afresh: the same values, types, order and parts."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_query import ask, journal  # noqa: F401 - the fixture
from tests.unit.test_query_shapes import ORDERS
from trellis import Harness
from trellis.harness import harness as harness_module
from trellis.harness.tools import query

pytestmark = pytest.mark.usefixtures("journal")

TEXTS = {
    "json": json.dumps(
        [
            {"id": 12345678901234567890, "p": "12.50", "c": "007", "x": 0.1 + 0.2},
            {"id": 7, "p": None, "c": "8", "x": 1e-3},
        ]
    ),
    "held": json.dumps({"orders": ORDERS, "refunds": [{"id": 1, "amt": "2.25"}]}),
    "json-lines": "\n".join(json.dumps(r) for r in ORDERS),
    "csv": '﻿नाम;amount;when\n"a; b";1.50;2026-03-08T01:30:00-05:00\nc;N/A;\nd;-2.25;2026-03-08T12:00:00Z\n',
    "markdown": "| sku | units |\n|---|---|\n| A | 3 |\n| B | |\n",
    "lines": "first\nsecond, with a comma\n",
}
SQL = (
    "SELECT * FROM result",
    "SELECT * FROM (DESCRIBE result)",
)


@pytest.mark.parametrize("kind", list(TEXTS))
def test_a_cached_text_answers_as_it_does_parsed_afresh(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = TEXTS[kind]
    fresh = []
    for sql in SQL:  # each parsed afresh
        monkeypatch.setattr(query, "TYPED", query.Typed())
        fresh.append(ask(text, sql))
    assert query.TYPED.get(query.Typed.key(text)) is not None  # kept on the first load
    read: list[object] = []
    monkeypatch.setattr(query.DuckDB, "_read", lambda *a: read.append(a) or iter(()))
    assert [ask(text, sql) for sql in SQL] == fresh  # no text read again: the Parquet
    assert read == []
    if kind == "held":
        assert ask(text, "SELECT count(*) n FROM result_refunds") == "n\n1"


def test_the_least_recently_used_text_is_forgotten_past_the_bound() -> None:
    typed = query.Typed(most=10)
    typed.put(b"a", [(None, b"123456")])
    typed.put(b"b", [(None, b"1234")])
    assert typed.get(b"a") is not None  # now the most recently used
    typed.put(b"b", [(None, b"12"), ("x", b"34")])  # replaced, not added: now the newest
    assert typed.size == 10
    typed.put(b"c", [(None, b"1")])  # past the bound: "a" goes, used before "b" was replaced
    assert (typed.get(b"a"), typed.size) == (None, 5)
    assert typed.get(b"b") is not None and typed.get(b"c") is not None


@pytest.mark.parametrize("kind", ["held", "csv"])
def test_a_typed_folder_that_vanished_is_made_again(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process's typed folder is a temporary one: a temp cleaner (or a test rig) may remove
    it while the process lives. A later query of a text typed before, or of a new one, answers
    as it does parsed afresh — never a cached file that is no longer there."""
    monkeypatch.setattr(query, "TYPED", query.Typed())
    text = TEXTS[kind]
    first = ask(text, "SELECT * FROM result")
    assert query.TYPED._folder is not None
    shutil.rmtree(query.TYPED._folder)
    assert ask(text, "SELECT * FROM result") == first  # typed before
    other = TEXTS["json"]
    assert ask(other, "SELECT count(*) n FROM result") == "n\n2"  # a new one


#: a process that types one text, says its folder, and waits
HOLDS = """
import sys, time
from trellis.harness.tools import query
print(query.TYPED._folder, flush=True)
query.TYPED.put(b"k", [(None, b"[]")])
query.TYPED._home()
print(query.TYPED._folder, flush=True)
time.sleep(60)
"""


#: a process that keeps its typed tables as the code before the marker did: a plain temp folder
OLDER = """
import os, tempfile, time
folder = tempfile.mkdtemp(prefix="trellis-typed-")
open(os.path.join(folder, "1.parquet"), "wb").close()
print(folder, flush=True)
time.sleep(60)
"""


def test_a_folder_nothing_proves_dead_is_never_swept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A rolling deploy: a worker of the older code keeps typed tables in a folder with no
    marker while a new one starts and sweeps. Its folder stays; so does one a process is still
    making (its marker not in place yet), however long ago it was written: that process may
    live. Of a process of this code, the folder goes once its lock is free: it is dead."""
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    older, newer = (
        subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True)
        for code in (OLDER, HOLDS)
    )
    try:
        assert older.stdout is not None and newer.stdout is not None
        plain = Path(older.stdout.readline().strip())
        assert newer.stdout.readline() == "None\n"
        marked = Path(newer.stdout.readline().strip())
        making = tmp_path / f"{query.TYPED_PREFIX}making"
        making.mkdir()
        (making / f"{query.OWNER}.new").touch()
        strange = tmp_path / f"{query.TYPED_PREFIX}strange"  # its marker is no file of ours
        strange.mkdir()
        (strange / query.OWNER).symlink_to(tmp_path)
        query.sweep_typed()
        assert strange.is_dir()
        assert (plain / "1.parquet").is_file() and marked.is_dir() and making.is_dir()
        for process in (older, newer):
            process.kill()
            process.wait()
        query.sweep_typed()
        assert plain.is_dir() and making.is_dir()  # nothing says whose, or that it died
        assert not marked.exists()
        os.utime(plain, (0, 0))
        query.sweep_typed()
        assert plain.is_dir()
    finally:
        for process in (older, newer):
            process.kill()
            process.wait()


@pytest.mark.parametrize("without", ["the file system", "the system"])
def test_a_temp_folder_that_takes_no_lock_still_keeps_typed_tables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, without: str
) -> None:
    """No locks (a file system's; Windows, with no ``fcntl``): the folder has no marker, so no
    sweep takes it for dead."""

    def refused(*_: Any) -> None:
        raise OSError("no locks here")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if without == "the system":
        monkeypatch.setattr(query, "fcntl", None)
    else:
        monkeypatch.setattr(query.fcntl, "flock", refused)
    typed = query.Typed()
    folder = Path(typed._home())
    assert folder.is_dir() and list(folder.iterdir()) == []
    query.sweep_typed()
    assert folder.is_dir()
    del typed
    gc.collect()
    assert not folder.exists()  # its own end removes it


async def test_a_harness_sweeps_a_killed_processs_typed_tables_as_it_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A server that outlives a killed one, and types no table itself, leaves nothing of it."""
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    async with Harness(memory=False):
        killed = subprocess.Popen(  # noqa: ASYNC220 - the test's own, killed at once
            [sys.executable, "-c", HOLDS], env=env, stdout=subprocess.PIPE, text=True
        )
        assert killed.stdout is not None
        assert killed.stdout.readline() == "None\n"
        folder = Path(killed.stdout.readline().strip())
        killed.kill()
        killed.wait()
        assert folder.is_dir()  # noqa: ASYNC240
    assert not folder.exists()  # noqa: ASYNC240


def test_a_killed_processs_typed_tables_are_swept_and_a_live_ones_stay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The folder is made at the first table a process keeps, never at import; a killed
    process runs no finalizer, so the next to make its own, or a worker as it starts, removes
    what it left — by the lock a live process holds on its folder's marker, which its end lets go."""
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    started = [
        subprocess.Popen([sys.executable, "-c", HOLDS], env=env, stdout=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    try:
        folders = []
        for process in started:
            assert process.stdout is not None
            assert process.stdout.readline() == "None\n"  # imported: no folder yet
            folders.append(Path(process.stdout.readline().strip()))
        assert all(f.is_dir() for f in folders)
        started[0].kill()
        started[0].wait()
        assert folders[0].is_dir()  # left behind
        query.sweep_typed()
        assert [f.is_dir() for f in folders] == [False, True]
        started[1].kill()
        started[1].wait()
        own = query.Typed()
        assert folders[1].is_dir()  # nothing kept yet: nothing made, nothing swept
        assert Path(own._home()).is_dir()
        assert not folders[1].exists()
    finally:
        for process in started:
            process.kill()
            process.wait()


async def test_a_worker_sweeps_a_killed_processs_typed_tables_as_it_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A worker started again after a kill removes what the killed one left while it runs."""
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    killed = subprocess.Popen(  # noqa: ASYNC220 - the test's own, killed at once
        [sys.executable, "-c", HOLDS], env=env, stdout=subprocess.PIPE, text=True
    )
    assert killed.stdout is not None
    assert killed.stdout.readline() == "None\n"
    folder = Path(killed.stdout.readline().strip())
    killed.kill()
    killed.wait()

    async def echo(input: str) -> str:
        return input

    async with Harness(memory=False) as harness:
        worker = harness.worker([harness.wrap(echo, id="echo")])
        running = asyncio.create_task(worker.run())
        async with asyncio.timeout(30):
            while folder.exists():  # noqa: ASYNC110, ASYNC240 - another task removes it
                await asyncio.sleep(0.01)
        worker.stop()
        await running


def typed_in(temp: Path) -> set[Path]:
    return set(temp.glob(f"{query.TYPED_PREFIX}*"))


async def test_the_last_harness_closed_leaves_no_typed_tables_of_its_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The typed tables are kept for the process's harnesses: one closed while another is open
    leaves them, the last takes the folder with it. Another live process's stays, and a query
    after that (a harness opened again) makes a new one."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(query, "TYPED", query.Typed())
    monkeypatch.setattr(harness_module, "_OPEN", weakref.WeakSet())
    elsewhere = query.Typed()  # held as another live process holds its own
    other = Path(elsewhere._home())
    text, sql = TEXTS["held"], "SELECT count(*) n FROM result_refunds"
    async with Harness(memory=False):
        async with Harness(memory=False):
            assert await asyncio.to_thread(ask, text, sql) == "n\n1"
            [own] = typed_in(tmp_path) - {other}
        assert own.is_dir() and query.TYPED.get(query.Typed.key(text)) is not None
    assert not own.exists() and query.TYPED.size == 0
    assert query.TYPED.get(query.Typed.key(text)) is None
    async with Harness(memory=False):
        assert await asyncio.to_thread(ask, text, sql) == "n\n1"  # typed again
    assert typed_in(tmp_path) == {other}


def test_calls_made_at_once_keep_their_tables_in_one_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two threads that each type the process's first table make one folder between them: a
    second one, no longer named by the process, stayed after its tables were let go."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    typed, both = query.Typed(), threading.Barrier(2)
    made = tempfile.mkdtemp

    def slowly(*args: Any, **kwargs: Any) -> str:
        with contextlib.suppress(threading.BrokenBarrierError):
            both.wait(0.5)  # the other thread is here too, unless it waits for this one
        return made(*args, **kwargs)

    monkeypatch.setattr(query.tempfile, "mkdtemp", slowly)
    source = tmp_path / "t.parquet"
    source.write_bytes(b"x")
    threads = [
        threading.Thread(target=typed.put, args=(key, [(None, source)])) for key in (b"a", b"b")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(typed_in(tmp_path)) == 1
    typed.close()
    assert typed_in(tmp_path) == set()
