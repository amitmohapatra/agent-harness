"""Bounded containers for the harness's own client-side state: a long-lived process keeps a
little per tenant, tool, prompt or thread, and none of it may grow without bound (invariant
I9). Each holds at most ``maxsize`` entries and forgets the least recently used one past it —
which is always safe for what it holds: a cache read again, a set of what was already sent
(sent again), a log-once name (said again)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from typing import Final, cast

#: The default bound: generous for any one deployment's tenants, tools or prompts.
MAXSIZE: Final = 1024


class LRU[K, V]:
    """A mapping of at most ``maxsize`` entries: reading or writing one makes it the most
    recently used; past the bound the least recently used goes."""

    def __init__(
        self, maxsize: int = MAXSIZE, *, gone: Callable[[K, V], None] | None = None
    ) -> None:
        if maxsize < 1:
            raise ValueError("an LRU holds at least one entry")
        self.maxsize = maxsize
        #: told of each entry the mapping lets go of: one past its bound, or one discarded
        self.gone = gone
        self._data: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K, default: V | None = None) -> V | None:
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def __getitem__(self, key: K) -> V:
        value = self._data[key]
        self._data.move_to_end(key)
        return value

    def __setitem__(self, key: K, value: V) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._let_go(*self._data.popitem(last=False))

    def setdefault(self, key: K, make: Callable[[], V]) -> V:
        """The value of ``key``, made (``make()``) and kept when it is not there."""
        if key in self._data:
            return self[key]
        value = make()
        self[key] = value
        return value

    def pop(self, key: K, default: V | None = None) -> V | None:
        """``key``'s entry taken out (the caller's now: no entry let go of)."""
        return self._data.pop(key, default)

    def discard(self, key: K) -> None:
        """``key``'s entry let go of, if there is one (told: ``gone``)."""
        if key in self._data:
            self._let_go(key, self._data.pop(key))

    def _let_go(self, key: K, value: V) -> None:
        if self.gone is not None:
            self.gone(key, value)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[K]:
        return iter(list(self._data))

    def values(self) -> list[V]:
        return list(self._data.values())


class LRUSet[K]:
    """A set of at most ``maxsize`` members, the least recently added or touched forgotten
    past it."""

    def __init__(self, members: Iterable[K] = (), maxsize: int = MAXSIZE) -> None:
        self._data: LRU[K, None] = LRU(maxsize)
        for member in members:
            self.add(member)

    def add(self, member: K) -> None:
        self._data[member] = None

    def discard(self, member: K) -> None:
        self._data.pop(member)

    def __contains__(self, member: object) -> bool:
        return member in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)


#: How many names a "said once" warning remembers (a model name, a model type): past it the
#: least recently said may be said again.
SAID_ONCE: Final = 256


class Attached[K, V]:
    """A value for each object, kept on the object itself (an attribute named after ``name``):
    state that lives exactly as long as its object — a run's attempt (``Runtime``), a server a
    framework made. A process-wide ``WeakKeyDictionary`` holding it keeps both for good once the
    value reaches its key (a closure over it, an exception's traceback through the frames that
    held it): the table holds the value, the value the key. On the object, the two are one
    cycle, collected with it."""

    def __init__(self, name: str) -> None:
        self._name = f"_trellis_{name}"

    def get(self, owner: K, default: V | None = None) -> V | None:
        return vars(owner).get(self._name, default)

    def __getitem__(self, owner: K) -> V:
        return cast("V", vars(owner)[self._name])

    def __setitem__(self, owner: K, value: V) -> None:
        vars(owner)[self._name] = value

    def setdefault(self, owner: K, value: V) -> V:
        """``owner``'s value, ``value`` kept as it when it has none."""
        return cast("V", vars(owner).setdefault(self._name, value))

    def pop(self, owner: K, default: V | None = None) -> V | None:
        return vars(owner).pop(self._name, default)
