"""What in a tool set makes a model choose its tools badly, found before any run: tools whose
description is missing or too short to choose by, parameters nobody described, names a model
API refuses or that differ only in case and separators, tools described the same or almost the
same way (a model cannot tell when to use which), and more tools at once than a model chooses
among well — or than a provider takes.

:func:`lint` reads the tools' definitions (``ToolSpec``: a function's, an MCP server's through
the gateway, an OpenAPI operation's — whatever the source) and says what it found; it changes
nothing. The toolbox runs it each time it lists the tools anew, each tool found alike at most
a few earlier ones (``most``), and logs the set's findings and the first few
others, then how many more of each kind (``trellis.tools``, warnings); a team that wants a tool
set clean in CI asserts ``lint(...) == []`` in a test of its own. What a description should
say — what the tool is for, when to use it rather than a broader or narrower one — only its
author knows: the findings say where it is missing.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Final, Literal, NamedTuple

from trellis.contracts import ToolSpec

Code = Literal[
    "no_description",
    "short_description",
    "undescribed_parameter",
    "invalid_name",
    "similar_names",
    "same_description",
    "overlapping_descriptions",
    "many_tools",
    "too_many_tools",
]

#: Fewer words than this do not say what a tool is for, let alone when to use it.
MIN_DESCRIPTION_WORDS: Final = 5
#: The tool names the OpenAI API takes (letters, digits, ``_`` and ``-``, at most 64): a name
#: outside it fails the model call there and on gateways that follow it.
NAME: Final = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
#: Two descriptions sharing this share of their words (Jaccard) or more read as one: say in
#: each when to use it rather than the other.
OVERLAP: Final = 0.75
#: From this many tools offered at once, narrow them (a tool selector, or a framework's own tool
#: search): OpenAI's function-calling guide suggests fewer than 20 for accuracy.
MANY_TOOLS: Final = 20
#: The most tools the OpenAI API takes in one request.
MOST_TOOLS: Final = 128
#: Words that say nothing about when to use a tool.
_STOP: Final = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class Finding:
    """One thing to fix: which tool (``None``: the set), what, and how to say it better."""

    tool: str | None
    code: Code
    message: str

    def __str__(self) -> str:
        return f"{self.tool}: {self.message}" if self.tool else self.message


def lint(specs: Iterable[ToolSpec], *, most: int | None = None) -> list[Finding]:
    """What makes these tools hard for a model to choose among, in the tools' order: each
    tool's own findings, then the pairs', then the set's. ``most``: each tool found alike at
    most that many earlier ones, the first in order (the toolbox's: 2,000 operations described
    alike are 1,999,000 pairs, each a finding — 8 seconds and some 400 MB to build); with no
    tool alike more, the same findings. ``None``: every pair a finding can be about."""
    tools = list(specs)
    found = [f for spec in tools for f in _one(spec)]
    read = [_Read(spec, _key(spec.name), _words(spec.description)) for spec in tools]
    found.extend(f for _, f in sorted(_alike(read, most), key=lambda pair: pair[0]))
    if len(tools) > MOST_TOOLS:
        found.append(
            Finding(
                None,
                "too_many_tools",
                f"{len(tools)} tools: the OpenAI API takes at most {MOST_TOOLS} in one request — "
                "narrow them (a tool selector, a framework's own tool search) or split the agent",
            )
        )
    elif len(tools) >= MANY_TOOLS:
        found.append(
            Finding(
                None,
                "many_tools",
                f"{len(tools)} tools: models choose less reliably among many — narrow what each "
                "call is offered (a tool selector, a framework's own tool search)",
            )
        )
    return found


def _one(spec: ToolSpec) -> list[Finding]:
    found: list[Finding] = []
    name = spec.name
    if not NAME.match(name):
        found.append(
            Finding(
                name,
                "invalid_name",
                "a tool name has only letters, digits, _ and - and at most 64 characters",
            )
        )
    words = _words(spec.description)
    if not words:
        found.append(
            Finding(name, "no_description", "no description: say what it is for, and when")
        )
    elif len(spec.description.split()) < MIN_DESCRIPTION_WORDS:
        found.append(
            Finding(
                name,
                "short_description",
                f"the description is {len(spec.description.split())} words: say what it is "
                "for, and when to use it rather than a similar tool",
            )
        )
    properties = (spec.input_schema or {}).get("properties") or {}
    undescribed = [p for p, schema in properties.items() if not (schema or {}).get("description")]
    if undescribed:
        found.append(
            Finding(
                name,
                "undescribed_parameter",
                f"parameters with no description: {', '.join(undescribed)} — say what each "
                "takes (its format, an example)",
            )
        )
    return found


class _Read(NamedTuple):
    """A tool as the pair checks read it, worked out once: its definition, its name as two names
    are compared (:func:`_key`) and its description's words (:func:`_words`)."""

    spec: ToolSpec
    key: str
    words: set[str]


def _alike(read: list[_Read], most: int | None) -> list[tuple[tuple[int, int], Finding]]:
    """Each finding of :func:`_pair` with its pair of tools (by index), without trying every
    pair: a set of thousands has millions. Each tool is tried with the earlier ones a finding
    can be about, in their order: those named alike and those described the same, by grouping;
    those whose descriptions may share :data:`OVERLAP` of their words, by prefix filtering —
    each description's words rarest first, two descriptions that share that much share a word
    among each one's first ``len - floor(OVERLAP * len) + 1`` and are of sizes within
    :data:`OVERLAP` of each other, so no such pair is missed and few others are tried.
    ``most``: until that many are found alike (:func:`lint`)."""
    frequency = Counter(w for tool in read for w in tool.words)
    groups: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    seen: defaultdict[str, list[int]] = defaultdict(list)
    found: list[tuple[tuple[int, int], Finding]] = []
    for j, tool in enumerate(read):
        described = tool.spec.description.strip()
        keys = [("name", tool.key), *([("description", described)] if described else [])]
        n = len(tool.words)
        prefix = sorted(tool.words, key=lambda w: (frequency[w], w))[: n - int(OVERLAP * n) + 1]
        near = [_sized(seen[w], read, n) for w in prefix]
        alike, last = 0, -1
        for i in heapq.merge(*(groups[key] for key in keys), *near):  # each in index order
            if i == last:
                continue
            last = i
            for finding in _pair(read[i], tool):
                found.append(((i, j), finding))
                alike += 1
            if most is not None and alike >= most:
                break  # its first alike found: the others are not tried
        for key in keys:
            groups[key].append(j)
        for w in prefix:
            seen[w].append(j)
    return found


def _sized(earlier: list[int], read: list[_Read], n: int) -> Iterator[int]:
    """Of ``earlier``, those whose descriptions are of a size within :data:`OVERLAP` of ``n``
    words: no others can share that much."""
    return (i for i in earlier if min(n, m := len(read[i].words)) >= OVERLAP * max(n, m))


def _pair(a: _Read, b: _Read) -> list[Finding]:
    if a.spec.name != b.spec.name and a.key == b.key:
        return [
            Finding(
                b.spec.name,
                "similar_names",
                f"named like {a.spec.name} (they differ in case or separators only)",
            )
        ]
    described = a.spec.description.strip()
    if described and described == b.spec.description.strip():
        return [
            Finding(
                b.spec.name,
                "same_description",
                f"described as {a.spec.name} is: say what each is for, and when to use which",
            )
        ]
    one, other = a.words, b.words
    if one and other and len(one & other) / len(one | other) >= OVERLAP:
        return [
            Finding(
                b.spec.name,
                "overlapping_descriptions",
                f"described much as {a.spec.name} is: say in each when to use it rather than "
                "the other",
            )
        ]
    return []


def _key(name: str) -> str:
    return re.sub(r"[-_]", "", name).casefold()


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in _STOP}


__all__ = ["Finding", "lint"]
