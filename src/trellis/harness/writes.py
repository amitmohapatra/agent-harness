"""Side effects that must not hold a run: transcript and tool records, outcomes, verdicts.

A write is queued and the run moves on; a few workers drain the queue. A write that fails is
tried again — :data:`WRITE_ATTEMPTS` attempts in all, with full-jitter backoff — when the
failure may pass (the service unavailable, a timeout; not a refusal the same request would get
again). While the memory client's circuit is open (``CircuitOpenError``: the service down, the
call refused at once, nothing sent) a write spends no attempt: it waits the circuit's cool-down,
queued, and is tried again with its attempts whole — however long the outage lasts, bounded by
the queue (:data:`MAX_PENDING`; past it, a write is given up as a full queue's always is). Its
calls the service answered past their time (its own ``TIMEOUT``, a 504: the service is up, the
call is what takes too long — they open the circuit too) are counted across the cool-downs: a
write whose every call times out is given up after its attempts, not tried forever. A
write that still fails is never raised into the run, and never only a warning:

* counted (``trellis.writes.failed``, and ``trellis.writes.undelivered`` by outcome: kept in the
  spool or lost);
* traced: a ``write_failed`` span in the run's trace, its status an error;
* reported to the run's event listeners as a ``write_failed`` warning event;
* logged: an error, the first time a kind of write fails in this process (each later one a
  warning, so a long outage does not flood the log), with what the service said of it (a
  refused request's field errors);
* listed by ``trellis doctor`` while it waits in the spool (its "records failing" check).

A full queue holds the run instead of dropping the write: ``await submit(...)`` waits up to
:data:`SUBMIT_WAIT_SECONDS` for room, and only then gives the write up.

**What is guaranteed.** Every write is attempted at least once — in this process, or, with a
spool directory (``TRELLIS_SPOOL_DIR``), after the next start. A write given up on (its attempts
spent on failures that may pass, a queue that stayed full, the process stopping with it still
queued) is appended to ``<spool>/trellis-writes.jsonl`` when it can be described as data (a
transcript, a tool record, an outcome, a decision, catalog entries: ``record=``), and the next
harness that starts writing with the same directory replays the file and removes it — a
harness's directory is its deployment's own (``settings.deployment_spool``), so it replays
only the writes its own deployment left. Writes
are idempotent, so a replayed write that had in fact landed is stored once. Without a spool
directory — or for a write that is not data (a grounding check, the model key) — it is lost:
logged, counted (``trellis.writes.undelivered``, ``outcome=lost``) and reported. The queue is in
the process's memory: a process that dies without stopping (killed, out of memory) loses what
waits in it, spool or not.

Draining is automatic: when the event loop shuts down (``asyncio.run`` returning, a server
stopping) it cancels the workers, and a cancelled worker finishes the queue first, bounded by
:data:`DRAIN_SECONDS`; what is left then is spooled or counted lost. ``await harness.aclose()``
does the same explicitly.
"""

from __future__ import annotations

import asyncio
import functools
import importlib
import json
import logging
import os
import random
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import Context
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Final

from tenacity import AsyncRetrying, RetryCallState, retry_if_exception, stop_after_attempt

from trellis.harness import telemetry
from trellis.harness.events import RunEvents
from trellis.harness.telemetry import metrics
from trellis.memory.breaker import FAILURE_THRESHOLD
from trellis.memory.errors import CircuitOpenError
from trellis.memory.errors import MemoryError as MemoryServiceError
from trellis.memory.errors import TimeoutError as MemoryTimeout

#: File locks, where the system has them: Windows has none of these.
fcntl: Any = importlib.import_module("fcntl") if sys.platform != "win32" else None

log = logging.getLogger("trellis.writes")

#: Workers draining the queue concurrently.
WRITERS: Final = 4
#: Pending writes held at most; past it a write waits for room (:data:`SUBMIT_WAIT_SECONDS`).
MAX_PENDING: Final = 10_000
#: How long a write waits for room in a full queue before it is given up (spooled or lost).
SUBMIT_WAIT_SECONDS: Final = 5.0
#: How long a shutdown waits for the queue to empty.
DRAIN_SECONDS: Final = 10.0
#: Attempts per write — one more than the failed calls that open the memory client's circuit,
#: so a service down for every call opens it before a write runs out (the write then waits,
#: its attempts whole: :meth:`Writes._attempt`), and a write that does run out met a service
#: that answered other calls meanwhile — and the backoff ceiling of the first retry (doubled
#: after each).
WRITE_ATTEMPTS: Final = FAILURE_THRESHOLD + 1
WRITE_BACKOFF_SECONDS: Final = 0.5
#: The spool file, in the spool directory.
SPOOL_FILE: Final = "trellis-writes.jsonl"
#: How long a process waits before it tries the spool file's lock again: another holds it for
#: one line, or one rename.
LOCK_POLL_SECONDS: Final = 0.001
#: The key of a record whose place among others matters: its series and when it was queued
#: (``time.time()``); a replay keeps each series in that order (:func:`_in_order`).
ORDER: Final = "order"
#: The most the spool file may hold, in bytes: past it a write given up is lost, not kept (a
#: long outage must not fill the disk), said once until the spool is replayed.
MAX_SPOOL_BYTES: Final = 64 * 1024 * 1024
#: The most of a refusal's details a failed write says (the memory service's field errors).
DETAILS_MAX_CHARS: Final = 2000

Work = Callable[[], Awaitable[object]]
#: Turns a spooled record back into its write (``None``: nothing replays it here).
Replay = Callable[[dict[str, Any]], Work | None]


@dataclass(frozen=True, slots=True)
class _Item:
    label: str
    work: Work
    events: RunEvents | None
    #: the write as data, for the spool: what replays it after a restart
    record: dict[str, Any] | None = None


class Writes:
    """The queue and its workers, bound to the event loop that first used them. ``spool`` is
    the directory undelivered writes are kept in; ``replay`` turns a kept record back into its
    write."""

    def __init__(
        self, *, spool: str | os.PathLike[str] | None = None, replay: Replay | None = None
    ) -> None:
        self._queue: asyncio.Queue[_Item] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._workers: list[asyncio.Task[None]] = []
        #: the write each worker has in hand (what a worker that will not stop is holding)
        self._held: dict[asyncio.Task[None], _Item] = {}
        self._spool = Path(spool) if spool is not None else None
        self._replay = replay
        self._hurry = False
        #: the workers are told to stop (:meth:`_close`): each takes no other write
        self._closing = False
        #: writes given up and lost (not spooled)
        self.failed = 0
        #: writes given up and kept in the spool for the next start
        self.spooled = 0
        #: the spool reached :data:`MAX_SPOOL_BYTES` (said once)
        self._full = False

    def start(self) -> None:
        """Bind to the running loop now (and replay the spool), rather than at the first
        write."""
        self._ensure()

    async def submit(
        self,
        label: str,
        work: Work,
        *,
        events: RunEvents | None = None,
        record: dict[str, Any] | None = None,
    ) -> None:
        """Queue ``work``; with the queue full, wait for room (at most
        :data:`SUBMIT_WAIT_SECONDS`). ``record`` is the write as data, which the spool keeps
        when it cannot be delivered."""
        item = _Item(label, work, events, record)
        queue = self._ensure()
        try:
            queue.put_nowait(item)
            return
        except asyncio.QueueFull:
            pass
        try:
            async with asyncio.timeout(SUBMIT_WAIT_SECONDS):
                await queue.put(item)
        except TimeoutError:
            self._give_up(item, "the write queue stayed full")

    async def drain(self) -> None:
        """Wait until every queued write has been attempted."""
        if self._queue is not None and self._loop is asyncio.get_running_loop():
            await self._queue.join()

    async def aclose(self) -> None:
        """Drain (at most :data:`DRAIN_SECONDS`), then stop the workers: what is still queued
        is spooled or counted lost, and a worker whose write will not stop is left behind
        (:meth:`_left_behind`) rather than waited for without end. Closed from a loop other
        than the workers' (a harness served from another thread: uvicorn's), that is done on
        theirs while it runs; a loop that has stopped stopped its workers already (and they
        finished the queue)."""
        owner = self._loop
        if owner is not None and owner is not asyncio.get_running_loop():
            if owner.is_running():
                try:
                    await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(self._close(), owner)
                    )
                except asyncio.CancelledError:
                    task = asyncio.current_task()
                    if task is not None and task.cancelling():
                        raise  # this close was cancelled, not the loop it waited on
                    # their loop ended meanwhile: its shutdown stopped the workers
            self._workers.clear()
            self._queue = None
            return
        await self._close()

    async def _close(self) -> None:
        """:meth:`aclose`, on the workers' own loop."""
        try:
            async with asyncio.timeout(DRAIN_SECONDS):
                await self.drain()
        except TimeoutError:
            self._hurry = True  # the bound is spent: the workers give the rest up at once
        self._closing = True
        for worker in self._workers:
            worker.cancel()
        # a cancelled worker finishes what it holds within the drain bound (:meth:`_finish`);
        # one that has not ended a bound later holds a write that swallowed its cancellation
        # or waits on what never comes: it is left behind, said, never waited for without end
        stopped, deaf = (
            await asyncio.wait(self._workers, timeout=2 * DRAIN_SECONDS)
            if self._workers
            else (set(), set())
        )
        for worker in deaf:
            self._left_behind(worker)
        self._workers.clear()
        self._queue = None
        self._hurry = self._closing = False
        for worker in stopped:
            if not worker.cancelled() and (failed := worker.exception()) is not None:
                raise failed

    def _left_behind(self, worker: asyncio.Task[None]) -> None:
        """A worker that did not stop when cancelled: its write is given up (kept in the spool
        when it can be), with where it waits in the log."""
        # a worker is cancelled at once unless it holds one, and takes none after (:meth:`_work`)
        item = self._held.pop(worker)
        waiting: Any = worker.get_coro()  # down the awaits to the one that does not return
        names: list[str] = []
        while getattr(waiting, "cr_frame", None) is not None:
            names.append(waiting.cr_frame.f_code.co_name)
            waiting = waiting.cr_await
        at = " > ".join(names[-4:])
        log.error("trellis write: %s did not stop when the harness closed (at %s)", item.label, at)
        self._give_up(item, "did not stop when the harness closed")

    # ------------------------------------------------------------------ internals
    def _ensure(self) -> asyncio.Queue[_Item]:
        loop = asyncio.get_running_loop()
        if self._queue is None or self._loop is not loop:
            self._loop = loop
            self._queue = asyncio.Queue(MAX_PENDING)
            # in a context of their own: the workers outlive the run that happened to start
            # them, and belong to none (``trellis.current()`` is ``None`` there)
            self._workers = [
                loop.create_task(
                    self._work(self._queue), name=f"trellis-writes-{i}", context=Context()
                )
                for i in range(WRITERS)
            ]
            self._replayed(self._queue)
        return self._queue

    async def _work(self, queue: asyncio.Queue[_Item]) -> None:
        item: _Item | None = None
        me = asyncio.current_task()
        assert me is not None
        try:
            # a worker told to stop takes no other write: its cancellation reached the write in
            # its hand, and that write's code may have swallowed it (a call ended with its own
            # timeout instead: tried again, as a timeout is) — it stops all the same
            while not (self._closing or me.cancelling()):
                item = await queue.get()
                self._held[me] = item
                await self._attempt(item)
                queue.task_done()
                item = None
                self._held.pop(me, None)
        except asyncio.CancelledError:
            # The loop is going away: finish what was promised (the write that was cut off
            # included, writes are idempotent), within bounds; keep or count the rest.
            await self._finish(queue, item)
            raise
        await self._finish(queue, None)

    async def _finish(self, queue: asyncio.Queue[_Item], cut: _Item | None) -> None:
        """What is left once the worker is told to stop: the write it was cut off in (``cut``)
        and the queue, attempted within :data:`DRAIN_SECONDS` — none once the close's drain
        bound is spent (``_hurry``) or this one is, though a write swallowed the cancellation
        that said so — and the rest given up (kept in the spool, or counted lost)."""
        undone = [cut] if cut is not None else []  # taken from the queue, not marked done
        current: _Item | None = None
        me = asyncio.current_task()
        assert me is not None
        try:
            async with asyncio.timeout(DRAIN_SECONDS) as bound:
                while not (self._hurry or bound.expired()) and (undone or not queue.empty()):
                    current = undone.pop() if undone else queue.get_nowait()
                    self._held[me] = current
                    try:
                        await self._attempt(current)
                    finally:
                        queue.task_done()
                    current = None
        except (TimeoutError, asyncio.CancelledError):
            pass
        self._held.pop(me, None)
        left = [current] if current is not None else []  # cut off: marked done already
        for item in undone:
            queue.task_done()
            left.append(item)
        while not queue.empty():
            left.append(queue.get_nowait())
            queue.task_done()
        for undelivered in left:
            self._give_up(undelivered, "still undelivered when the process stopped")

    async def _attempt(self, item: _Item) -> None:
        def wait(state: RetryCallState) -> float:  # full jitter, not a secret
            return random.uniform(0, WRITE_BACKOFF_SECONDS * 2 ** (state.attempt_number - 1))

        # its calls the service answered past their time: counted across the circuit's
        # cool-downs (the service is up, and the call is what takes too long), where a call
        # that never reached it is not
        late = 0

        def tried(exc: BaseException) -> bool:
            nonlocal late
            late += isinstance(exc, MemoryTimeout)
            return _passing_now(exc) and late < WRITE_ATTEMPTS

        while True:
            try:
                async for attempt in AsyncRetrying(
                    stop=stop_after_attempt(WRITE_ATTEMPTS),
                    retry=retry_if_exception(tried),
                    wait=wait,
                    sleep=asyncio.sleep,
                    reraise=True,
                ):
                    with attempt:
                        await item.work()
                return
            except CircuitOpenError as down:
                # the service is down (its client's circuit is open): nothing was sent, and the
                # write waits it out, queued, its attempts whole for when the circuit lets it by
                cool = max(down.retry_after or 0.0, WRITE_BACKOFF_SECONDS)
                log.warning("trellis write: %s waits %gs, not sent: %s", item.label, cool, down)
                await asyncio.sleep(cool)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._give_up(item, _why(exc), keep=_passing(exc))
                return

    def _give_up(self, item: _Item, reason: str, *, keep: bool = True) -> None:
        """The write will not be delivered by this process: kept in the spool when it can be
        (``keep``: its failure may pass, so the same write may land later), else lost —
        either way counted, traced, reported to the run and logged (see the module)."""
        if keep and self._kept(item):
            self.spooled += 1
            outcome, said = SPOOLED, f"{item.label} failed and is kept for the next start"
        else:
            self.failed += 1
            outcome, said = LOST, f"{item.label} failed and is lost"
        metrics.write_failed(item.label)
        metrics.write_undelivered(item.label, outcome)
        _logged(item.label, f"trellis write: {said}: {reason}")
        events = item.events
        if events is not None:
            events.warning("write_failed", f"{said}: {reason}")
            run = events.context.agent_run_id
            telemetry.failure(
                events.trace_run or run,
                run,
                f"write_failed {item.label}",
                reason,
                {"trellis.write": item.label, "trellis.write.outcome": outcome},
            )

    def _kept(self, item: _Item) -> bool:
        if self._spool is None or item.record is None:
            return False
        line = json.dumps({"label": item.label, **item.record}, default=str)
        path = self._spool / SPOOL_FILE
        try:
            self._spool.mkdir(parents=True, exist_ok=True)
            held = _size(path)
            if held + len(line) + 1 > MAX_SPOOL_BYTES:
                if not self._full:
                    log.error(
                        "the write spool %s is full (%d bytes): writes given up are lost "
                        "until it is replayed at the next start",
                        path,
                        held,
                    )
                    self._full = True
                return False
            # locked by another process: it adds a line, or claims the file (a new one then)
            while (spool := _locked(path, "ab")) is None:
                time.sleep(LOCK_POLL_SECONDS)
            with spool:
                spool.write(f"{line}\n".encode())
        except OSError as exc:
            log.error("the write spool %s cannot be written: %s", self._spool, exc)
            return False
        return True

    def _replayed(self, queue: asyncio.Queue[_Item]) -> None:
        """Queue what an earlier process kept. The file is claimed first (renamed, under its
        lock: no process is adding a line to it, and none adds one after), so two processes
        sharing the directory replay it once."""
        if self._spool is None or self._replay is None:
            return
        spool = self._spool / SPOOL_FILE
        claimed = self._spool / f"{SPOOL_FILE}.{uuid.uuid4().hex}.replaying"
        try:
            while (held := _locked(spool)) is None:  # a line is being added
                time.sleep(LOCK_POLL_SECONDS)
            with held:
                if fcntl is None:  # Windows renames no open file
                    held.close()
                spool.replace(claimed)
        except OSError:  # nothing kept (or another process took it)
            return
        lines = claimed.read_text(encoding="utf-8").splitlines()
        claimed.unlink()
        found: list[tuple[dict[str, Any], Work]] = []
        for line in lines:
            try:
                record = json.loads(line)
                work = self._replay(record)
            except (ValueError, KeyError, TypeError) as exc:
                log.error("a spooled write cannot be read, dropped: %s: %.200s", exc, line)
                continue
            if work is None:
                log.error("nothing here replays the spooled write %.200s", line)
                continue
            found.append((record, work))
        replayed = 0
        for record, work in _in_order(found):
            item = _Item(str(record.get("label", "replay")), work, None, record)
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:
                self._kept(item)  # back to the spool, for the start after this one
                continue
            replayed += 1
        log.info("replaying %d spooled write(s) from %s", replayed, self._spool)


def _locked(path: Path, mode: str = "r+b") -> IO[bytes] | None:
    """``path`` open and locked until it is closed; ``None`` while another process holds it, or
    when it is no longer the file at ``path`` (claimed since it was opened). Open without a
    lock where nothing takes one (the file system, Windows)."""
    file: IO[bytes] = path.open(mode)
    if fcntl is None:
        return file
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.path.samestat(os.fstat(file.fileno()), path.stat()):
            return file
    except (BlockingIOError, FileNotFoundError):
        pass
    except OSError:
        return file
    file.close()
    return None


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:  # nothing kept, or claimed meanwhile
        return 0


def _in_order(found: list[tuple[dict[str, Any], Work]]) -> list[tuple[dict[str, Any], Work]]:
    """The spooled writes to replay, those of one series (:data:`ORDER`: a conversation's
    turns, which memory keeps as they arrive) in the order they were first queued: the spool has
    them as the stopping workers gave them up, and several workers replay it at once. Each is
    sent after those before it in its series that are not sent yet, so whichever a worker
    takes first, the series lands in order; one refused before it holds back no other."""
    series: dict[Any, list[Work]] = {}
    sent: set[Work] = set()

    async def upto(*works: Work) -> None:
        for work in works:
            if work in sent:
                continue
            try:
                await work()
            except Exception as exc:
                if work is works[-1] or _passing(exc):
                    raise
            else:
                sent.add(work)

    ordered: list[tuple[dict[str, Any], Work]] = []
    by_time = sorted(found, key=lambda kept: kept[0].get(ORDER, ["", 0.0])[1])
    for n, (record, work) in enumerate(by_time):
        turns = series.setdefault(record.get(ORDER, [n])[0], [])
        turns.append(work)
        ordered.append((record, functools.partial(upto, *turns)))
    return ordered


#: What became of a write given up (``trellis.writes.undelivered``'s ``outcome``).
SPOOLED: Final = "spooled"
LOST: Final = "lost"
#: The kinds of writes whose first failure in this process was logged as an error.
_ERRORS_SAID: set[str] = set()


def _logged(label: str, message: str) -> None:
    """An error the first time ``label`` fails in this process, a warning after (bounded: one
    entry per kind of write)."""
    if label in _ERRORS_SAID:
        log.warning("%s", message)
        return
    _ERRORS_SAID.add(label)
    log.error("%s (said once as an error; later failures of %s are warnings)", message, label)


def _why(exc: Exception) -> str:
    """What a write's failure says: its type and message, and the details the memory service
    gave with it — a refused request's field errors, each field and why (never the values
    sent), at most :data:`DETAILS_MAX_CHARS` of them."""
    said = f"{type(exc).__name__}: {exc}"
    details = exc.details if isinstance(exc, MemoryServiceError) else None
    if not details:
        return said
    return f"{said} {json.dumps(details, default=str)[:DETAILS_MAX_CHARS]}"


def _passing(exc: BaseException) -> bool:
    """Whether a write's failure may pass (tried again, spooled when it does not): its own
    ``retryable``, else yes."""
    return isinstance(exc, Exception) and bool(getattr(exc, "retryable", True))


def _passing_now(exc: BaseException) -> bool:
    """Whether a write is tried again at once, an attempt spent: a failure that may pass, but
    not an open circuit (:meth:`Writes._attempt` waits its cool-down, spending none)."""
    return _passing(exc) and not isinstance(exc, CircuitOpenError)
