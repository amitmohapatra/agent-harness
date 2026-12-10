"""A value read from a service and kept fresh: what the key is, the memory tools listed, an
agent's toolbox.

Read once, kept for ``ttl`` seconds, read again after that — one read at a time, however many
runs ask at once. While the service cannot be reached the last value read is kept (and asked
again after ``retry`` seconds, so a service that is down is not asked by every run): an outage
degrades to what was known. Only a value that was never read raises, and so does an error the
caller says no stale value may hide (``fatal``: a key the service now refuses). A value its
source said changed is read again at the next ask (:meth:`Fresh.expire`, :class:`Changed`).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from typing import Final

log = logging.getLogger("trellis.fresh")
#: The least time between two reads again that errors suggest (:meth:`Changed.suspected`):
#: a model sending bad arguments again and again costs one read per interval, not one a call.
SUSPECT_SECONDS: Final = 30.0


class Fresh[T]:
    def __init__(
        self,
        read: Callable[[], Awaitable[T]],
        *,
        what: str,
        ttl: float,
        retry: float,
        fatal: tuple[type[Exception], ...] = (),
    ) -> None:
        self._read = read
        self._what = what
        #: how long a value read is kept, and how long after a failed read it is read again
        #: (changed at any time: the next ask goes by them)
        self.ttl = ttl
        self.retry = retry
        self._fatal = fatal
        #: when the value was last read, or a read of it failed; whether that read failed
        self._at = -math.inf
        self._failed = False
        self._lock = asyncio.Lock()
        #: the last value read (``None`` before the first)
        self.value: T | None = None

    async def get(self) -> T:
        async with self._lock:
            now = _now()
            kept = self.retry if self._failed else self.ttl
            if self.value is not None and now < self._at + kept:
                return self.value
            try:
                self.value = await self._read()
            except self._fatal:
                raise
            except Exception as exc:
                if self.value is None:
                    raise
                log.warning(
                    "%s could not be read again (%s: %s): the last one read is used",
                    self._what,
                    type(exc).__name__,
                    exc,
                )
                self._at, self._failed = now, True
                return self.value
            self._at, self._failed = now, False
            return self.value

    def expire(self) -> None:
        """The value is read again at the next :meth:`get` (its source said it changed)."""
        self._at = -math.inf


class Changed:
    """A source's word that what it lists changed: :attr:`count` grows at each, and whoever
    keeps its listing reads it again when the count is not the one it read at (``tools.
    toolbox``). Said by the source itself (MCP's ``notifications/tools/list_changed``), or
    suspected from a call's error (an unknown tool, arguments that no longer fit): at most once
    every :data:`SUSPECT_SECONDS`."""

    def __init__(self) -> None:
        self.count = 0
        self._suspected = -math.inf

    def said(self) -> None:
        self.count += 1

    def suspected(self) -> None:
        now = _now()
        if now - self._suspected >= SUSPECT_SECONDS:
            self._suspected = now
            self.count += 1


def _now() -> float:
    return time.monotonic()
