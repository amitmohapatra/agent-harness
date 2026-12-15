"""A JSON result's structure, read for ``tools.query``'s tables (``query.json_parts``) — from
the value read whole (:func:`summary`) or streamed, a token at a time, by ijson's C parser
(:func:`scanned`), in memory that grows with the result's shape, never with its rows — and
its tables' rows read back one at a time (:class:`Streamed`), for a result too large to read
whole.

What a table is decided by needs only a summary of each array (:class:`Arr`: how many
elements, whether all are objects or all arrays of values, the objects' keys and the arrays
of objects their fields hold, merged) and of each object outside arrays (:class:`Obj`). An
object inside an array is no more than its keys and its fields' arrays: a row's other values
are its cells, which DuckDB reads.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Final

import ijson

log = logging.getLogger("trellis.tools")

#: Whether a value is an array, asked in C (``map``) of each value of a row.
_LIST: Final = list.__instancecheck__
#: How much of a text a streamed read encodes at a time.
CHUNK_CHARS: Final = 1 << 20


class Obj:
    """An object outside arrays: its keys, as first met, and its fields' objects and arrays
    (``held``), summarized."""

    __slots__ = ("held", "keys")

    def __init__(self) -> None:
        self.keys: dict[str, None] = {}
        self.held: dict[str, Obj | Arr] = {}


class Arr:
    """An array: how many elements (``n``); whether every one is an object (``objects``), is
    no object or array (``flat``), is an array of values (``lists``); the objects' keys as
    first met, and, by field, the arrays of objects those fields hold, as one (``fields``);
    the arrays' first values, whether every later one is text (``texts``) and the longest
    (``width``)."""

    __slots__ = (
        "fields",
        "first",
        "flat",
        "keys",
        "lists",
        "n",
        "objects",
        "texts",
        "width",
    )

    def __init__(self) -> None:
        self.n = 0
        self.objects = self.flat = self.lists = self.texts = True
        self.keys: dict[str, None] = {}
        self.fields: dict[str, Arr] = {}
        self.first: list[Any] = []
        self.width = 0

    def add(self, element: Any) -> None:
        """One more element, read whole."""
        self.n += 1
        if isinstance(element, dict):
            self.flat = self.lists = False
            if not self.keys.keys() >= element.keys():
                self.keys.update(dict.fromkeys(element))
            if any(map(_LIST, element.values())):
                self._fields(element)
            return
        self.objects = False
        if not isinstance(element, list):
            self.lists = False
            return
        self.flat = False
        values = not any(isinstance(v, dict | list) for v in element)
        self.listed(len(element), values, element, all(isinstance(v, str) for v in element))

    def _fields(self, element: dict[str, Any]) -> None:
        """The arrays of objects an object element's fields hold, as one a field."""
        for key, value in element.items():
            if isinstance(value, list) and value and all(isinstance(o, dict) for o in value):
                held = self.fields.setdefault(key, Arr())
                for row in value:
                    held.add(row)

    def listed(self, size: int, values: bool, first: list[Any], texts: bool) -> None:
        """One more element that is an array: ``size`` long, of values only or not, its values
        (kept for the first) all text or not."""
        if not values:
            self.lists = False
            return
        self.width = max(self.width, size)
        if self.n == 1:
            self.first = list(first)
        else:
            self.texts = self.texts and texts


def absorb(fields: dict[str, Arr], key: str, found: Arr) -> None:
    """``found`` (an array of objects) is one more of ``key``'s: merged into what ``fields``
    holds for it (``found`` used up)."""
    held = fields.get(key)
    if held is None:
        fields[key] = found
        return
    held.n += found.n
    held.keys.update(found.keys)
    for inner, more in found.fields.items():
        absorb(held.fields, inner, more)


def summary(value: Any) -> Obj | Arr | None:
    """A JSON value read whole, summarized (the module); ``None`` for a scalar."""
    if isinstance(value, dict):
        found = Obj()
        found.keys = dict.fromkeys(value)
        for key, inner in value.items():
            held = summary(inner)
            if held is not None:
                found.held[key] = held
        return found
    if not isinstance(value, list):
        return None
    arr = Arr()
    for element in value:
        arr.add(element)
    return arr


# --------------------------------------------------------------------------- streamed
class Chunks:
    """A text as the file ijson reads: its UTF-8 a chunk at a time (a lone surrogate as
    ``?``, as a result written to a file is)."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0

    def read(self, size: int) -> bytes:
        chunk = self.text[self.at : self.at + size]
        self.at += len(chunk)
        return chunk.encode("utf-8", "replace")


def text_lines(text: str, size: int = CHUNK_CHARS) -> Iterator[str]:
    """``text``'s lines, as ``str.splitlines`` splits them, a chunk of the text at a time (a
    line break split across two chunks makes an empty line more)."""
    carry = ""
    for at in range(0, len(text), size):
        lines = (carry + text[at : at + size]).splitlines(keepends=True)
        carry = lines.pop() if lines[-1].splitlines() == [lines[-1]] else ""
        for line in lines:
            yield line.splitlines()[0]
    if carry:
        yield carry


Done = Callable[[Any], None]


class _Root:
    """Where the scan starts: the document's value."""

    def __init__(self) -> None:
        self.found: Obj | Arr | None = None

    def on(self, event: str, value: Any, stack: list[Any]) -> None:
        if event == "start_map":
            stack.append(_Object(self.hold))
        elif event == "start_array":
            stack.append(_Array(self.hold))

    def hold(self, found: Obj | Arr) -> None:
        self.found = found


class _Object:
    """An object outside arrays (:class:`Obj`)."""

    def __init__(self, done: Done) -> None:
        self.obj = Obj()
        self.key = ""
        self.done = done

    def on(self, event: str, value: Any, stack: list[Any]) -> None:
        if event == "map_key":
            self.key = value
            self.obj.keys[value] = None
        elif event == "end_map":
            stack.pop()
            self.done(self.obj)
        elif event == "start_map":
            stack.append(_Object(self.hold))
        elif event == "start_array":
            stack.append(_Array(self.hold))

    def hold(self, found: Obj | Arr) -> None:
        self.obj.held[self.key] = found


class _Array:
    """An array (:class:`Arr`), each element counted as it starts."""

    def __init__(self, done: Done) -> None:
        self.arr = Arr()
        self.done = done

    def on(self, event: str, value: Any, stack: list[Any]) -> None:
        arr = self.arr
        if event == "end_array":
            stack.pop()
            self.done(arr)
            return
        arr.n += 1
        if event == "start_map":
            arr.flat = arr.lists = False
            stack.append(_Row(arr))
        elif event == "start_array":
            arr.objects = arr.flat = False
            stack.append(_List(arr))
        else:
            arr.objects = arr.lists = False


class _Row:
    """An object in an array: its keys, and its fields' arrays of objects (``Arr.fields``);
    an object in it is a cell, not read."""

    def __init__(self, arr: Arr) -> None:
        self.arr = arr
        self.key = ""

    def on(self, event: str, value: Any, stack: list[Any]) -> None:
        if event == "map_key":
            self.key = value
            if value not in self.arr.keys:
                self.arr.keys[value] = None
        elif event == "end_map":
            stack.pop()
        elif event == "start_array":
            stack.append(_Array(self.hold))
        elif event == "start_map":
            stack.append(_Skip())

    def hold(self, found: Arr) -> None:
        if found.n and found.objects:
            absorb(self.arr.fields, self.key, found)


class _List:
    """An array in an array: how long, whether of values only, whether all text (and the
    first one's values: ``Arr.listed``)."""

    def __init__(self, arr: Arr) -> None:
        self.arr = arr
        self.size = 0
        self.values = self.texts = True
        self.first: list[Any] = []

    def on(self, event: str, value: Any, stack: list[Any]) -> None:
        if event == "end_array":
            stack.pop()
            self.arr.listed(self.size, self.values, self.first, self.texts)
        elif event in ("start_map", "start_array"):
            self.values = False
            stack.append(_Skip())
        else:
            self.size += 1
            self.texts = self.texts and isinstance(value, str)
            if self.arr.n == 1:
                self.first.append(value)


class _Skip:
    """A value nothing is read of, to its end."""

    def __init__(self) -> None:
        self.depth = 1

    def on(self, event: str, value: Any, stack: list[Any]) -> None:
        if event in ("start_map", "start_array"):
            self.depth += 1
        elif event in ("end_map", "end_array"):
            self.depth -= 1
            if not self.depth:
                stack.pop()


#: ijson's C parser (an install without it fails here, never reads at a tenth of its speed),
#: and its pure-Python one: the C one refuses a whole number past 64 bits (``integer
#: overflow``), so a result holding such ids is read by the Python one — said in the log: it
#: reads 10 MB in 2.5 s where the C one takes 0.24 s.
FAST: Final = ijson.get_backend("yajl2_c")
EXACT: Final = ijson.get_backend("python")


def scanned(text: str) -> tuple[Obj | Arr | None, bool, Any] | None:
    """``text`` as JSON, streamed (ijson): its value summarized, whether it is JSON Lines (an
    object a line, as ``query`` reads them: each line read whole), and the ijson backend that
    read it (:data:`FAST`, else :data:`EXACT`); ``None`` when it is no JSON."""
    for backend in (FAST, EXACT):
        root = _Root()
        stack: list[Any] = [root]
        try:
            for event, value in backend.basic_parse(Chunks(text), use_float=True):
                stack[-1].on(event, value, stack)
        except ijson.JSONError as exc:
            if "integer overflow" in str(exc):
                log.warning(
                    "a result of %d characters holds a whole number past 64 bits: "
                    "streamed by ijson's Python parser, ten times slower",
                    len(text),
                )
                continue
            extra = "trailing garbage" in str(exc) or "Additional data" in str(exc)
            if not extra or not _OBJECT.match(text):
                return None
            found = _lines(text)
            return None if found is None else (*found, backend)
        return root.found, False, backend
    return None  # pragma: no cover - the Python parser reads any whole number


#: A text that starts with an object (its spaces left out, never copied).
_OBJECT: Final = re.compile(r"\s*\{")


def _lines(text: str) -> tuple[Arr, bool] | None:
    """JSON Lines, a line at a time; ``None`` when a line is no JSON."""
    arr = Arr()
    try:
        for line in text_lines(text):
            if line.strip():
                arr.add(json.loads(line))
    except ValueError:
        return None
    return arr, True


class Unreadable(ValueError):
    """A table of a streamed result whose rows were not read back as its structure counted
    them (a key with a dot in it, which ijson's paths cannot tell from a deeper key)."""


class Streamed:
    """A text's values at a path, read again from the text, one at a time (ijson): an array's
    elements, an object's entries or the object; each counted against what its summary
    said (:class:`Unreadable` when it differs)."""

    def __init__(self, text: str, lines: bool, backend: Any = FAST) -> None:
        self.text = text
        self.lines = lines
        self.backend = backend

    def elements(self, path: tuple[str, ...], node: Arr) -> Iterator[Any]:
        if self.lines and not path:
            return (json.loads(line) for line in text_lines(self.text) if line.strip())
        prefix = ".".join([*path, "item"])
        found = self.backend.items(Chunks(self.text), prefix, use_float=True)
        return _counted(found, node.n, path)

    def entries(self, path: tuple[str, ...], node: Obj) -> Iterator[tuple[str, Any]]:
        found = self.backend.kvitems(Chunks(self.text), ".".join(path), use_float=True)
        return _counted(found, len(node.keys), path)

    def whole(self, path: tuple[str, ...], node: Obj) -> Any:
        found = self.backend.items(Chunks(self.text), ".".join(path), use_float=True)
        [value] = list(_counted(found, 1, path))
        return value


def _counted(found: Iterable[Any], expected: int, path: tuple[str, ...]) -> Iterator[Any]:
    count = 0
    for count, value in enumerate(found, start=1):  # noqa: B007 - counted after
        yield value
    if count != expected:
        raise Unreadable(
            f"the table at {'.'.join(path) or 'the top'} could not be read back: {count} values "
            f"where its structure has {expected} (a key with a dot in it?)"
        )
