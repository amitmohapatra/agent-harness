"""Skills from the stores teams keep them in — edited at any time, per tenant, workspace, user
and agent — given to an agent where its framework takes them (``trellis.skills``):

    src = skills.combine(skills.directory("skills"), my_store)
    ReAct("...", model, skills=src)                          # create_agent: middleware(skills=src)
    create_deep_agent(model, **deep_agent(sandbox(), skills=src))
    ClaudeAgentOptions(plugins=[skills.claude(src)])         # kimi(..., skills=src)
    SandboxAgent(..., capabilities=[*Capabilities.default(), skills.openai(src)])
    Agent(..., tools=[*skills.function_tools(src)])          # a graph bound by hand: skills.tools

The harness finds them when it wraps the agent (``Adapter.carried_skills``) and each run gets
them where its framework reads skills (:func:`give`): Claude's plugin, Kimi's skills folder, an
OpenAI ``SandboxAgent``'s ``Skills`` capability, a Deep Agent's route, filled by the harness;
anywhere else :data:`LIST_SKILLS` and :data:`LOAD_SKILL` and the listing with its context
(:func:`told`).

A source (:class:`SkillSource`, a customer's store implements it) answers three questions for a
:class:`Scope`: ``list`` — the skills it has there (:class:`SkillInfo`: name, description,
version, the level it is kept at, enabled or not); ``load`` — one version's ``SKILL.md`` body
and the paths of its other files; ``read_file`` — one of those files. ``changed_since`` is
optional: a cheap check that spares a listing. Built in (``trellis.skills``):
:func:`directory` (``SKILL.md`` folders), :func:`bifrost` (the gateway's skills repository),
:func:`langfuse` (Langfuse prompts tagged as skills), and :func:`combine`.

Which skill a name means (:meth:`SkillSet.pinned`): every source's skills of the run's scope,
the one at the most specific level winning — agent over user over workspace over tenant over
the platform-wide sources — then the first source in the order given; a winner that is
disabled hides the name. Per run:

* **the scope** is the run's (its tenant, workspace, user and agent); outside a run, the one
  given (``scope=``), else the default tenant's;
* **the versions are pinned** at the run's first use and kept in its journal
  (``repository.journaled``, the stored prompts' pin): a resumed run uses the versions it saw;
  an edit applies from the next run, never mid-run;
* **a skill deleted** (or a version its source no longer serves) fails soft: the model reads
  why, the run goes on;
* **a source that is down** stands at what it last listed for that scope (said once per run as
  a ``skills_unavailable`` warning); one never read lists nothing, and the run goes on;
* **skill text is data**, capped: a description at :data:`MAX_DESCRIPTION` characters on one
  line, a body at :data:`MAX_BODY`, a file at :data:`MAX_FILE`; a name is the Agent Skills
  spec's (lowercase letters, digits and single hyphens, at most 64), any other skipped.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import itertools
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, runtime_checkable

import regex

from trellis.contracts import ConfigurationError, ToolError, ToolSpec, stable_id
from trellis.harness import own_runs, telemetry
from trellis.harness.bounded import LRU
from trellis.harness.journal import content_key
from trellis.harness.repository import (
    BIFROST,
    RETRY_SECONDS,
    TTL_SECONDS,
    Kept,
    NotFound,
    digest,
    front_matter,
    inside,
    journaled,
)
from trellis.harness.runtime import Runtime, add_context, current
from trellis.harness.sandbox import SandboxSource, holds_skills, read_skill, skills_read
from trellis.harness.sandbox.base import SKILLS_PATH, runnable
from trellis.harness.tools.base import FRESHNESS, STATIC, Tool

if TYPE_CHECKING:
    from bifrost_sdk.admin import Admin

log = logging.getLogger("trellis.skills")

#: The levels a skill is kept at, from the least specific: a name at a later level wins.
LEVELS: Final = ("platform", "tenant", "workspace", "user", "agent")
Level = Literal["platform", "tenant", "workspace", "user", "agent"]
#: The tenant of code that is not wrapped and names none.
DEFAULT_TENANT: Final = "default"
#: Where a Deep Agent finds the skills (its ``skills=`` source, a route of its backend).
SKILLS_ROOT: Final = f"{SKILLS_PATH}/"
SKILL_MD: Final = "SKILL.md"
#: The Claude plugin the skills are a local plugin of (``trellis:<skill>``), and what the
#: folder a plugin is written in is named with, before the run's own part (or its set's).
PLUGIN: Final = "trellis"
RUN_FOLDER: Final = "trellis-skills-"
#: The event, and the span attribute ``trellis.skills``, a run's pinned versions are said with;
#: the code of the warning a source that is down, or a skill that is gone, is said with.
EVENT: Final = "skills"
UNAVAILABLE: Final = "skills_unavailable"
#: The tools of an engine with no skills slot (:meth:`SkillSet.tools`).
#: What ``load_skill`` adds where the run's commands run in the harness's sandbox
#: (``sandbox.holds_skills``), which holds the skill there for them (``with_skills``).
IN_SANDBOX: Final = "\n\nFor a command, these files are in {folder}/."
#: What Deep Agents' ``execute`` says where its shell is the harness's and a route of its
#: backend serves the run's skills (``deep_agent(skills=)``): the harness writes a skill there,
#: at this path, before a command runs (``with_skills``; ``middleware._skills_in_shell``).
FOR_COMMANDS: Final = (
    f"For a command, a skill's files are in {SKILLS_ROOT}<name>/: run its scripts by that path."
)
LIST_SKILLS: Final = "list_skills"
LOAD_SKILL: Final = "load_skill"
SKILL_TOOLS: Final = (LIST_SKILLS, LOAD_SKILL)
#: What a run offered those tools is told with its context (:func:`told`), before its skills
#: (a line each); the most characters of a page of ``list_skills``'s lines; the most of the
#: lines a run is told; and what is said of the rest.
NOTE: Final = (
    "## Skills\n"
    "Each skill below is this team's written procedure for one kind of task. Its steps and "
    "output rules differ from what you would do without it, even for a quick question. When "
    f"the user's request is about a listed skill's subject, in any words, call {LOAD_SKILL}(name) "
    "before your other tools and follow it."
)
NOTE_CHARS: Final = 8_000
#: The most characters of those lines a run is told with its context: as much as Claude Code's
#: listing is raised to where the harness gives it skills (``adapters.claude.SKILLS_BUDGET``),
#: as Deep Agents and Kimi Code list every skill with what it is for.
LISTING_CHARS: Final = 100_000
#: The skills past those lines, by name only (as Claude Code keeps every skill's name), so the
#: model sees every one and picks for itself; ``names`` is them, comma-separated.
MORE: Final = (
    "Other skills, by name only: {names}. "
    f"{LOAD_SKILL}(name) reads one; {LIST_SKILLS}(query) finds them with what each is for."
)
#: What a page of ``list_skills`` says of the pages after it.
NEXT_PAGE: Final = (
    f"- and {{more}} more: {LIST_SKILLS}(page={{page}}) lists them, {LIST_SKILLS}(query) finds them"
)
#: What a run is told whose framework's own slot lists only some of its skills (an OpenAI
#: sandbox agent's ``Skills``): the others' names.
REST: Final = (
    "## Skills\n"
    "More skills than your skills listing shows, by name only: {names}. "
    f"{LOAD_SKILL}({{argument}}) reads one; {LIST_SKILLS}(query) finds them with what each is "
    "for. Before you work on a task one of them covers, read it and follow it."
)
#: Why a graph whose tools are fixed, bound without the skill tools, takes no skills.
UNBOUND: Final = (
    f"its tools are fixed when it is built and none is {LOAD_SKILL} or {LIST_SKILLS}: bind "
    "skills.tools(src) into the graph, or build a Deep Agent with "
    "create_deep_agent(model, **deep_agent(skills=src)) (Deep Agents' own skills)"
)
#: Why a run of an agent given skills through the skill tools has neither (:func:`told`).
REMOVED: Final = (
    f"it was given skills, but {LIST_SKILLS} and {LOAD_SKILL}, the tools its model reads them "
    "with, were removed from its sources (agent.sources replaced after h.wrap): add tools with "
    "agent.tools.use(...), or where the framework takes them, and keep the sources h.wrap gave"
)
#: Why a Deep Agent whose skills middleware reads skills of its own only takes none of the
#: run's (:class:`SlotOfItsOwn`): how to build it so it reads both.
SLOT_OF_ITS_OWN: Final = (
    "its Deep Agents skills middleware reads skills of its own, never the run's: build it with "
    "create_deep_agent(model, **deep_agent(skills=src)), or keep your own skill paths beside "
    "the run's with given = deep_agent(your_backend, skills=src) and create_deep_agent(model, "
    "backend=given['backend'], skills=[*given['skills'], '/your/skills/'])"
)
#: What the harness's removed ``skills=`` (``Harness``, ``h.wrap``) says to do instead
#: (``removed``): the skills are given where the agent's framework takes them.
SKILLS_GIVEN: Final = (
    "give the skills where the agent's framework takes them (docs/skills.md): "
    "ReAct(..., skills=src); create_agent(..., middleware=middleware(skills=src)); "
    "create_deep_agent(model, **deep_agent(backend, skills=src)); a graph that binds its tools: "
    "tools=[..., *skills.tools(src)]; an OpenAI Agent: tools=[..., *skills.function_tools(src)]; "
    "a SandboxAgent: capabilities=[..., skills.openai(src)]; "
    "ClaudeAgentOptions(plugins=[..., skills.claude(src)]); kimi(..., skills=src); "
    "a function: @skills.given(src)"
)
#: Why one agent cannot take two sets of skills.
TWO_SETS: Final = (
    "it is given two different sets of skills: give one (skills.combine(...) makes one of several)"
)
#: What a skill tool says in a run given no skills (``h.harness_tools()`` bound to a graph).
NO_SKILLS: Final = "this run has no skills"
#: A pattern ``list_skills`` takes (as Claude's tool search has a regex variant beside its BM25
#: one): Python's syntax, any case, searched in each skill's name and what it is for; at most
#: :data:`MAX_PATTERN` characters, and :data:`PATTERN_SECONDS` over all of a run's skills (a
#: pattern that backtracks without end is stopped, said so).
MAX_PATTERN: Final = 200
PATTERN_SECONDS: Final = 0.5
#: BM25's constants (term saturation, length normalisation) for ranking skills to a request.
BM25_K1: Final = 1.2
BM25_B: Final = 0.75
#: The skills' texts whose terms are kept, computed once: a listing of thousands is ranked
#: for every run.
TERMS_KEPT: Final = 20_000
#: What a skill's text may hold: it is data, never the system's own instructions.
MAX_DESCRIPTION: Final = 1024
MAX_BODY: Final = 32_000
MAX_FILE: Final = 256 * 1024
MAX_NAME: Final = 64
NAME: Final = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
#: How many skills are loaded at once when a framework reads them all (Deep Agents' listing).
LOADS_AT_ONCE: Final = 16
#: How long a listing asked outside a run is kept (a run lists at its start).
OUTSIDE_TTL_SECONDS: Final = 30.0


@dataclass(frozen=True, slots=True)
class Scope:
    """Whose skills: a tenant's, and within it a workspace's, a user's and an agent's."""

    tenant: str = DEFAULT_TENANT
    workspace: str | None = None
    user: str | None = None
    agent: str | None = None

    @classmethod
    def of(cls, runtime: Runtime) -> Scope:
        identity = runtime.identity
        return cls(identity.tenant, identity.workspace, identity.user, identity.agent_id)

    def key(self) -> tuple[str, str | None, str | None, str | None]:
        return (self.tenant, self.workspace, self.user, self.agent)


@dataclass(frozen=True, slots=True)
class SkillInfo:
    """One skill a source has in a scope: its version (any string the source can serve again
    by :meth:`SkillSource.load`), the level it is kept at, and whether it is on."""

    name: str
    description: str
    version: str
    updated_at: datetime | None = None
    level: Level = "platform"
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class SkillDoc:
    """One version of a skill: its ``SKILL.md`` body (without front matter) and the paths of
    its other files."""

    body: str
    files: tuple[str, ...] = ()


@runtime_checkable
class SkillSource(Protocol):
    """Where skills come from. ``load`` and ``read_file`` raise a ``LookupError`` for a name,
    version or file the source does not have (now). Optional: ``async def
    changed_since(scope, cursor: datetime) -> bool`` — whether anything of ``scope`` changed
    since ``cursor`` (``False`` keeps the last listing); ``async def read_bytes(name, version,
    path, scope) -> bytes`` — a file as its bytes (an image, a font, a model a script reads),
    for a source that holds files that are not text (without it, ``read_file``'s text is the
    file)."""

    @property
    def label(self) -> str: ...

    async def list(self, scope: Scope) -> Sequence[SkillInfo]: ...

    async def load(self, name: str, version: str, scope: Scope) -> SkillDoc: ...

    async def read_file(self, name: str, version: str, path: str, scope: Scope) -> str: ...


@dataclass(frozen=True, slots=True)
class Chosen:
    """A skill as a run pinned it: which version, from which source, kept at which level."""

    name: str
    description: str
    version: str
    source: str
    level: Level

    def record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "source": self.source,
            "level": self.level,
        }

    @classmethod
    def of_record(cls, data: Mapping[str, Any]) -> Chosen:
        return cls(**data)

    def skill_md(self, listed: int | None = None) -> str:
        """The front matter of its ``SKILL.md`` (the description a JSON string, valid YAML). For
        an agent that lists at most ``listed`` characters of a description and a skill's
        ``when_to_use`` whole (Kimi Code: ``Profile.described``), a longer description is
        written as its first ``listed`` characters, cut at a space, and the rest as its
        ``when_to_use``: the agent's model reads all of it, as Claude Code's and Deep Agents'
        read a description of up to :data:`MAX_DESCRIPTION` characters."""
        head, rest = parted(self.description, listed) if listed else (self.description, "")
        when = f"when_to_use: {json.dumps(rest)}\n" if rest else ""
        return f"---\nname: {self.name}\ndescription: {json.dumps(head)}\n{when}---\n"


def parted(text: str, most: int) -> tuple[str, str]:
    """``text`` as its first part of at most ``most`` characters, as a JavaScript agent counts
    them (UTF-16 code units: a character past the Basic Multilingual Plane is two), cut at the
    last space where there is one (a text of no spaces, Chinese, at a character), and the rest;
    ``(text, "")`` when it fits, read on one line as a listing shows it."""
    line = " ".join(text.split())
    if len(line.encode("utf-16-le", "surrogatepass")) // 2 <= most:
        return line, ""
    # the first character past ``most``: there is one, the line being longer
    sizes = itertools.accumulate(2 if ord(char) > 0xFFFF else 1 for char in line)
    cut = next(n for n, size in enumerate(sizes) if size > most)
    space = line.rfind(" ", 0, cut + 1)
    cut = space if space > 0 else cut
    return line[:cut].rstrip(), line[cut:].strip()


def capped(text: str, most: int, *, between: str = "\n\n") -> str:
    """``text`` cut at ``most`` characters, saying so (after ``between``)."""
    if len(text) <= most:
        return text
    return f"{text[:most]}{between}[cut: {len(text) - most} more characters; at most {most}]"


def _described(text: str) -> str:
    """A description on one line, capped: what the skills listing shows."""
    return capped(" ".join(text.split()), MAX_DESCRIPTION, between=" ")


def _relative(path: str) -> bool:
    """Whether a skill's file path stays in its folder on every system: no root, drive or
    share at its start, no ``..`` part, read at ``/`` and at ``\\`` alike (a path a source
    serves can carry Windows' separator: ``..\\x`` leaves the folder there)."""
    pure = PureWindowsPath(path)
    return bool(pure.parts) and not pure.anchor and ".." not in pure.parts


def valid_name(name: str) -> bool:
    return len(name) <= MAX_NAME and NAME.fullmatch(name) is not None


def allowed(meta: Mapping[str, Any], scope: Scope) -> bool:
    """A shared skill's allow-list (``tenants:``, ``users:`` in its front matter): none, or
    one that names the scope's."""
    for key, value in (("tenants", scope.tenant), ("users", scope.user)):
        listed = meta.get(key)
        if listed is None:
            continue
        names = [listed] if isinstance(listed, str) else [str(n) for n in listed]
        if value not in names:
            return False
    return True


# --------------------------------------------------------------------------- relevance
@functools.lru_cache(maxsize=TERMS_KEPT)
def _terms(text: str) -> tuple[str, ...]:
    """``text``'s terms for matching: each word's character trigrams (a word of three
    characters or fewer whole), lowercased — a word is letters and digits, so ``_`` and ``-``
    part words (``stock_level`` is ``stock level``, as a tool's name is read). No word list and
    no language's rules: a word's other forms share most of its trigrams."""
    out: list[str] = []
    for word in re.findall(r"[^\W_]+", text.lower()):
        out.extend([word] if len(word) <= 3 else [word[i : i + 3] for i in range(len(word) - 2)])
    return tuple(out)


def relevance(texts: Sequence[str], query: str) -> list[float]:
    """How much each of ``texts`` is about ``query``: BM25 of the query's terms
    (:func:`_terms`) — a term fewer texts hold counts more; 0: no term shared. What ranks the
    skills to a request (:func:`ranked`) and the tools a window holds back to a task
    (``middleware.FitWindow``'s ``tool_search``)."""
    docs = [_terms(text) for text in texts]
    if not docs:
        return []
    average = sum(map(len, docs)) / len(docs) or 1.0
    held = Counter(t for doc in docs for t in set(doc))
    asked = set(_terms(query))

    def score(doc: tuple[str, ...]) -> float:
        counts = Counter(doc)
        norm = BM25_K1 * (1 - BM25_B + BM25_B * len(doc) / average)
        return sum(
            math.log(1 + (len(docs) - held[t] + 0.5) / (held[t] + 0.5))
            * counts[t]
            * (BM25_K1 + 1)
            / (counts[t] + norm)
            for t in asked & counts.keys()
        )

    return [score(doc) for doc in docs]


def ranked(chosen: Sequence[Chosen], query: str) -> list[Chosen]:
    """``chosen`` with the skills ``query`` is about first (:func:`relevance` over each skill's
    name and description), then by name (ties, and the skills it shares no term with)."""
    scores = relevance([f"{c.name.replace('-', ' ')} {c.description}" for c in chosen], query)
    scored = sorted(zip(scores, chosen, strict=True), key=lambda p: (-p[0], p[1].name))
    return [c for _, c in scored]


def matching(chosen: Sequence[Chosen], pattern: str) -> list[Chosen]:
    """``chosen`` whose name or description ``pattern`` finds (``re.search``'s syntax, any
    case), in their order; a pattern too long, not one, or too slow over them is refused."""
    if len(pattern) > MAX_PATTERN:
        raise ToolError(f"a pattern is at most {MAX_PATTERN} characters", source="tools")
    try:
        compiled = regex.compile(pattern, regex.IGNORECASE | regex.VERSION0)
    except regex.error as exc:
        raise ToolError(f"not a pattern: {exc}", source="tools") from None
    until = time.monotonic() + PATTERN_SECONDS
    found = []
    try:
        for c in chosen:
            left = until - time.monotonic()
            if left <= 0:
                raise TimeoutError
            if compiled.search(f"{c.name}\n{c.description}", timeout=left):
                found.append(c)
    except TimeoutError:
        raise ToolError(
            f"the pattern ran over {PATTERN_SECONDS} s over the skills: write a simpler one",
            source="tools",
        ) from None
    return found


def line(chosen: Chosen) -> str:
    """A skill as a listing says it: its name and what it is for."""
    return f"- {chosen.name}: {chosen.description}"


def name_list(chosen: Sequence[Chosen]) -> str:
    """Skills told by name only, in their order: comma-separated."""
    return ", ".join(c.name for c in chosen)


def paged(lines: Sequence[str], page: int = 1, size: int = NOTE_CHARS) -> tuple[list[str], int]:
    """Page ``page`` (from 1) of ``lines``, each page at most ``size`` characters of them (a
    page of ``list_skills``: :data:`NOTE_CHARS`), and how many lines come after it."""
    start, end, used, at = 0, 0, 0, 1
    for n, text in enumerate(lines):
        used += len(text)
        if used > size:
            if at == page:
                break
            start, used, at = n, len(text), at + 1
        end = n + 1
    if at < page:  # past the last page
        return [], 0
    return list(lines[start:end]), len(lines) - end


# --------------------------------------------------------------------------- the set
@dataclass(slots=True)
class _Listed:
    """A source's last listing of a scope, and when it was read."""

    at: datetime
    skills: list[SkillInfo]


class SkillSet:
    """Skill sources, combined (:func:`combine`), and the adapters into each framework's own
    skills slot. One shared object, never copied (a framework that copies what it is given
    per run — the OpenAI Agents SDK's capabilities — keeps this one)."""

    __slots__ = ("_by_label", "_docs", "_listed", "_outside", "_runs", "_shown", "sources")

    def __copy__(self) -> SkillSet:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> SkillSet:
        return self

    def __init__(self, sources: Sequence[SkillSource]) -> None:
        if not sources:
            raise ConfigurationError("skills.combine(...) takes at least one source")
        for source in sources:
            if not isinstance(source, SkillSource):
                raise ConfigurationError(f"not a skill source: {source!r} (list, load, read_file)")
        labels = [s.label for s in sources]
        doubled = sorted({label for label in labels if labels.count(label) > 1})
        if doubled:
            raise ConfigurationError(f"two skill sources are labelled {', '.join(doubled)}")
        self.sources = list(sources)
        self._by_label = {s.label: s for s in self.sources}
        #: each source's last listing per scope: what stands while it is down
        self._listed: LRU[tuple[Any, ...], _Listed] = LRU()
        #: one version of a skill of a scope, once loaded
        self._docs: LRU[tuple[Any, ...], SkillDoc] = LRU()
        #: what one attempt of a run pinned, and which sources it said were down
        self._runs: weakref.WeakKeyDictionary[Runtime, dict[str, Chosen]] = (
            weakref.WeakKeyDictionary()
        )
        #: what code that is not wrapped pinned, per scope, for a while
        self._outside: LRU[tuple[Any, ...], tuple[float, dict[str, Chosen]]] = LRU()
        #: what one attempt's framework slot lists (:meth:`in_slot`)
        self._shown: weakref.WeakKeyDictionary[Runtime, dict[str, Chosen]] = (
            weakref.WeakKeyDictionary()
        )

    @property
    def label(self) -> str:
        return " + ".join(self._by_label)

    # ------------------------------------------------------------------ which skills
    async def pinned(self, scope: Scope | None = None) -> dict[str, Chosen]:
        """The skills by name, sorted: inside a run its scope's, pinned at its first use (the
        journal's on a resume); otherwise ``scope``'s (else the default tenant's), kept for
        :data:`OUTSIDE_TTL_SECONDS`."""
        runtime = current()
        if runtime is None:
            return await self._outside_pinned(scope or Scope())
        found = self._runs.get(runtime) or self._shared(runtime)
        if found is not None:
            return found
        async with runtime.replay.exclusive(EVENT):
            found = self._runs.get(runtime) or self._shared(runtime)
            if found is not None:
                return found
            listed = await journaled(
                runtime,
                content_key(EVENT, self.label),
                lambda: self._choose(Scope.of(runtime), runtime),
                dump=lambda chosen: [c.record() for c in chosen.values()],
                load=lambda kept: {c["name"]: Chosen.of_record(c) for c in kept},
            )
            self._runs[runtime] = listed
            runtime.skill_sets.append(self)
        versions = {c.name: c.version for c in listed.values()}
        runtime.skill_versions |= versions  # which of them it uses, kept past its end (trail)
        runtime.events.custom(EVENT, versions=versions)
        telemetry.attribute("trellis.skills", ",".join(f"{n}@{v}" for n, v in versions.items()))
        return listed

    def _shared(self, runtime: Runtime) -> dict[str, Chosen] | None:
        """What another set of the same sources pinned for the run (two agents of a team, each
        given the source): the one pin, never two versions of a skill in a run."""
        same = next((s for s in runtime.skill_sets if same_sources(s, self)), None)
        if same is None:
            return None
        self._runs[runtime] = same._runs[runtime]
        return self._runs[runtime]

    async def listed(self) -> tuple[list[Chosen], list[Chosen]]:
        """What a listing of the run's skills shows with what each is for, and the others,
        told by name only: the pinned skills by name, as many as their lines fit
        :data:`LISTING_CHARS`, then the rest. Never in the order of the words the run's
        request shares with them: a request in another language, or in other words, shares
        none, and the model reads the listing and picks for itself (the rest it finds with
        ``list_skills(query)``, in its own words). The same listing call after call, so a
        prompt cache keeps it."""
        chosen = list((await self.pinned()).values())
        shown, _ = paged([line(c) for c in chosen], size=LISTING_CHARS)
        return chosen[: len(shown)], chosen[len(shown) :]

    async def in_slot(self) -> dict[str, Chosen]:
        """The skills a framework's own slot lists in the run, by name: every one where the
        framework lists them its own way, however many (``Adapter.lists_every_skill``: Claude
        Code, Kimi Code, a Deep Agent's route); else :meth:`listed`'s, and its run takes the
        skill tools for the rest (:func:`told`) — every one of an agent's own in a team, whose
        run takes no tools for them. Outside a run, every one."""
        runtime = current()
        if runtime is None:  # outside a run: the default tenant's, every one
            return await self.pinned()
        found = self._shown.get(runtime)
        if found is None:
            given = runtime.agent.skills
            told_rest = given is not None and same_sources(given, self)  # :func:`_rest`
            if runtime.agent.adapter.lists_every_skill or not told_rest:
                shown = list((await self.pinned()).values())
            else:
                shown, _ = await self.listed()
            found = self._shown[runtime] = {c.name: c for c in sorted(shown, key=lambda c: c.name)}
        return found

    def in_slot_now(self) -> dict[str, Chosen]:
        """What :meth:`in_slot` gave last for the run, without asking: for a framework that
        reads the listing synchronously, after it was chosen."""
        runtime = current()
        if runtime is not None:
            return self._shown.get(runtime, {})
        kept = self._outside.get(Scope().key())
        return kept[1] if kept is not None else {}

    async def _outside_pinned(self, scope: Scope) -> dict[str, Chosen]:
        now = asyncio.get_running_loop().time()
        kept = self._outside.get(scope.key())
        if kept is not None and now - kept[0] < OUTSIDE_TTL_SECONDS:
            return kept[1]
        chosen = await self._choose(scope, None)
        self._outside[scope.key()] = (now, chosen)
        return chosen

    async def _choose(self, scope: Scope, runtime: Runtime | None) -> dict[str, Chosen]:
        """Every source's listing of ``scope``, merged: per name the most specific level wins,
        then the source given first; a disabled winner hides the name."""
        best: dict[str, tuple[tuple[int, int], SkillInfo, SkillSource]] = {}
        listings = await asyncio.gather(*(self._listing(s, scope, runtime) for s in self.sources))
        for order, (source, listing) in enumerate(zip(self.sources, listings, strict=True)):
            for info in listing:
                if not valid_name(info.name):
                    log.warning(
                        "skill %r of %s: not a skill name; skipped", info.name, source.label
                    )
                    continue
                rank = (LEVELS.index(info.level), -order)
                held = best.get(info.name)
                if held is None or rank > held[0]:
                    best[info.name] = (rank, info, source)
        return {
            name: Chosen(name, _described(info.description), info.version, source.label, info.level)
            for name, (_, info, source) in sorted(best.items())
            if info.enabled
        }

    async def _listing(
        self, source: SkillSource, scope: Scope, runtime: Runtime | None
    ) -> list[SkillInfo]:
        """``source``'s skills in ``scope``: asked again (or, with ``changed_since``, only when
        something changed); while it is down, its last listing of the scope."""
        key = (source.label, *scope.key())
        last = self._listed.get(key)
        try:
            changed = getattr(source, "changed_since", None)
            if last is not None and changed is not None and not await changed(scope, last.at):
                return last.skills
            now = datetime.now(UTC)
            skills = list(await source.list(scope))
        except Exception as exc:
            standing = "its last listing stands" if last is not None else "it lists nothing"
            said = (
                f"skill source {source.label} could not be read ({type(exc).__name__}: {exc}): "
                f"{standing}"
            )
            if runtime is not None:
                runtime.events.warning(UNAVAILABLE, said)
            log.warning("%s", said)
            return last.skills if last is not None else []
        self._listed[key] = _Listed(now, skills)
        return skills

    # ------------------------------------------------------------------ what a skill says
    async def document(self, name: str, scope: Scope | None = None) -> SkillDoc:
        """The pinned version of ``name``: its body capped, its files. A skill not pinned, or
        one its source no longer serves, is a :class:`ToolError` saying why (the model reads
        it, the run goes on)."""
        chosen, given = await self._chosen(name, scope)
        key = (chosen.source, *given.key(), name, chosen.version)
        found = self._docs.get(key)
        if found is not None:
            return found
        source = self._by_label[chosen.source]
        try:
            loaded = await source.load(name, chosen.version, given)
        except Exception as exc:
            raise self._gone(chosen, exc) from exc
        files = tuple(f for f in loaded.files if _relative(f))  # never a path out of it
        found = self._docs[key] = SkillDoc(capped(loaded.body, MAX_BODY), files)
        return found

    async def read_file(self, name: str, path: str, scope: Scope | None = None) -> str:
        """One file of the pinned version of ``name``, capped at :data:`MAX_FILE`: what a
        model reads of it."""
        return capped(await self._whole(name, path, scope), MAX_FILE)

    async def _whole(self, name: str, path: str, scope: Scope | None = None) -> str:
        """One file of the pinned version of ``name``, whole."""
        chosen, given = await self._chosen(name, scope)
        doc = await self.document(name, scope)
        if path not in doc.files:
            raise ToolError(f"skill {name} has no file {path!r}", source="tools")
        try:
            return await self._by_label[chosen.source].read_file(name, chosen.version, path, given)
        except Exception as exc:
            raise self._gone(chosen, exc, path) from exc

    async def files_of(self, name: str, listed: int | None = None) -> dict[str, bytes]:
        """Every file of the pinned version of ``name`` by its path in the skill: its
        :data:`SKILL_MD` (:meth:`full_text`, for an agent that lists ``listed`` characters of
        a description) and each file it lists, whole and as its bytes (not cut at
        :data:`MAX_FILE` as a model reads one, nor read as text: a script or its data cut, or
        an image read as text, would run wrong) — what a framework's folder or sandbox holds of
        it (Claude's and Kimi's plugin folder, the OpenAI sandbox agent's ``load_skill``, the
        harness's sandbox: ``SandboxSource.with_skills``)."""
        files = {SKILL_MD: (await self.full_text(name, listed=listed)).encode()}
        for path in (await self.document(name)).files:
            files[path] = await self._bytes(name, path)
        return files

    async def _bytes(self, name: str, path: str) -> bytes:
        """One file the pinned version of ``name`` lists, whole, as its bytes: its source's
        ``read_bytes`` where it has one, else its text."""
        chosen, given = await self._chosen(name, None)
        source = self._by_label[chosen.source]
        read = getattr(source, "read_bytes", None)
        if read is None:
            return (await self._whole(name, path)).encode()
        try:
            return bytes(await read(name, chosen.version, path, given))
        except Exception as exc:
            raise self._gone(chosen, exc, path) from exc

    async def full_text(
        self, name: str, scope: Scope | None = None, listed: int | None = None
    ) -> str:
        """``SKILL.md`` as a framework reads it: its front matter (for an agent that lists
        ``listed`` characters of a description: :meth:`Chosen.skill_md`), then its body."""
        chosen, _ = await self._chosen(name, scope)
        return f"{chosen.skill_md(listed)}\n{(await self.document(name, scope)).body}\n"

    async def _chosen(self, name: str, scope: Scope | None) -> tuple[Chosen, Scope]:
        runtime = current()
        given = Scope.of(runtime) if runtime is not None else (scope or Scope())
        chosen = (await self.pinned(given if runtime is None else None)).get(name)
        if chosen is None:
            raise ToolError(f"no skill {name!r} for this run", source="tools")
        return chosen, given

    def _gone(self, chosen: Chosen, exc: Exception, path: str | None = None) -> ToolError:
        what = f"{path} of skill {chosen.name}" if path else f"skill {chosen.name}"
        said = (
            f"{what} cannot be read: this run uses version {chosen.version} of "
            f"{chosen.source}, which does not serve it now ({type(exc).__name__}: {exc})"
        )
        runtime = current()
        if runtime is not None:
            runtime.events.warning(UNAVAILABLE, said)
        return ToolError(said, source="tools")


def combine(*sources: SkillSource | SkillSet) -> SkillSet:
    """Skill sources as one: a name kept at a more specific level wins (agent, user,
    workspace, tenant, then the platform-wide sources), then the source given first."""
    flat: list[SkillSource] = []
    for given in sources:
        flat.extend(given.sources if isinstance(given, SkillSet) else [given])
    return SkillSet(flat)


def skill_set(given: Any) -> SkillSet | None:
    """``given`` as a :class:`SkillSet` when it is skills (a set, or one source), else
    ``None``."""
    if isinstance(given, SkillSet):
        return given
    return SkillSet([given]) if isinstance(given, SkillSource) else None


class SlotOfItsOwn(ConfigurationError):
    """A framework's own skills slot holds skills of its own only: the run's would never reach
    it (``Adapter.give_skills``)."""


class SlotClosed(ConfigurationError):
    """A framework's own skills slot is turned off in the target's options (Claude's ``tools``
    leaving out ``Skill``, or disallowing it): the run's skills would never reach its model
    (``Adapter.give_skills``)."""


def given_set(given: Any) -> SkillSet | None:
    """``given`` (a skill source, or several combined) as a :class:`SkillSet`; ``None`` for
    none; anything else refused."""
    found = skill_set(given) if given is not None else None
    if given is not None and found is None:
        raise ConfigurationError(f"not skills: {given!r} (a skill source, or skills.combine)")
    return found


#: The attribute what carries an agent's skills to the harness keeps them in: the harness's
#: middleware (``ReAct(skills=)``, ``middleware(skills=)``), a Deep Agent's skills route
#: (``deep_agent(skills=)``), a function (``trellis.skills.given``).
CARRIED: Final = "trellis_skills"


def carried(value: Any) -> SkillSet | None:
    """The skills ``value`` carries (:data:`CARRIED`), else ``None``."""
    found = getattr(value, CARRIED, None)
    return found if isinstance(found, SkillSet) else None


def carried_by_tool(run: Any) -> SkillSet | None:
    """The skills the harness's skill tools behind ``run`` (a tool's function: :func:`_behind`)
    carry (``trellis.skills.tools``, ``trellis.skills.function_tools``), else ``None``."""
    behind = _behind(run)
    return behind.carried if behind is not None else None


def carried_by_route(tool: Any) -> SkillSet | None:
    """The skills a Deep Agents file tool's :data:`SKILLS_ROOT` route carries
    (``deep_agent(skills=)``: the backend of the middleware its code closes over), else
    ``None``."""
    for code in (getattr(tool, "coroutine", None), getattr(tool, "func", None)):
        for held in _closed_over(code):
            routes = getattr(getattr(held, "backend", None), "routes", None)
            found = carried(routes.get(SKILLS_ROOT)) if isinstance(routes, dict) else None
            if found is not None:
                return found
    return None


def one(sets: Sequence[SkillSet]) -> SkillSet | None:
    """The one set of skills an agent carries (the first, where it carries the same skills
    twice: one object, which pins each run's versions); ``None`` for none. Two that hold
    other sources are refused (:data:`TWO_SETS`)."""
    if not sets:
        return None
    first = sets[0]
    if not all(same_sources(s, first) for s in sets[1:]):
        raise ConfigurationError(TWO_SETS)
    return first


def same_sources(a: SkillSet, b: SkillSet) -> bool:
    return [*map(id, a.sources)] == [*map(id, b.sources)]


def team(carried: Sequence[Sequence[SkillSet]]) -> None:
    """Refused where a run of a team, each agent carrying skills of its own (``carried``: each
    one's sets), could not tell them apart: two sets on one agent (:func:`one`), or two
    sources of one label, which a resumed run finds its pinned skills by (:class:`SkillSet`)."""
    found = [s for sets in carried if (s := one(sets)) is not None]
    sources = {id(source): source for s in found for source in s.sources}
    if sources:
        SkillSet([*sources.values()])


def give(agent: Any) -> None:
    """The skills ``agent`` carries where its framework takes them (``trellis.skills``:
    ``ReAct(skills=)``, ``deep_agent(skills=)``, ``skills.tools``, ``skills.openai``,
    ``skills.claude``, ``kimi(skills=)``, ``skills.given``; ``Adapter.carried_skills`` finds
    them), given once: in its framework's own skills slot where the harness fills one
    (``Adapter.give_skills``: Claude's plugin, Kimi's skills folder, an OpenAI
    ``SandboxAgent``'s ``Skills``, a Deep Agent's route), else :data:`LIST_SKILLS` and
    :data:`LOAD_SKILL` among its tools and the listing with each run's context (:func:`told`),
    which the agent then says (``Agent._skills_by_tool``): a run with neither tool is refused.

    A slot that cannot take the run's skills — one holding skills of its own only
    (:class:`SlotOfItsOwn`), one the options turn off (:class:`SlotClosed`) — is refused: never
    the skill tools instead, which would tell the listing beside each question of an agent
    whose own slot is where it belongs. So is a graph whose tools are fixed when it is built
    that binds neither skill tool (:data:`UNBOUND`): its model would be told to call a tool it
    does not have."""
    try:
        target, sets = agent.adapter.carried_skills(agent.target)
        found = agent.skills = one(sets)
    except ConfigurationError as exc:
        raise ConfigurationError(f"{agent.id}: {exc}") from None
    agent.target = target
    if found is None:
        return
    try:
        slotted = agent.adapter.give_skills(agent.target, found)
    except (SlotOfItsOwn, SlotClosed) as exc:
        raise ConfigurationError(f"{agent.id}: {exc}") from None
    if slotted is not None:
        agent.target = slotted
        return
    if agent.adapter.fixed_tools and not agent.adapter.binds(agent.target, SKILL_TOOLS):
        raise ConfigurationError(f"{agent.id}: {UNBOUND}")
    agent._skills_by_tool = True
    agent.sources.append(SkillTools())


def share(parent: Any, child: Any) -> None:
    """``child`` — a sub-agent ``parent``'s framework runs, at work as an agent of its own
    (``background.agent_for``) — has ``parent``'s tool sources, and its skills through the skill
    tools: its own where it carries some (their tools kept, whatever ``parent`` was given),
    else ``parent``'s."""
    own = [s for s in child.sources if isinstance(s, SkillTools)]
    held = any(isinstance(s, SkillTools) for s in parent.sources)
    child.sources = [*parent.sources, *(() if held else own)]
    if child.skills is None and parent._skills_by_tool:
        child.skills, child._skills_by_tool = parent.skills, True


def deep_agent(backend: Any = None, *, skills: Any = None) -> dict[str, Any]:
    """``create_deep_agent``'s arguments for a graph given ``skills`` (a skill source, or
    several combined) through Deep Agents' own skills mechanism: ``skills=[SKILLS_ROOT]`` and a
    ``CompositeBackend`` whose :data:`SKILLS_ROOT` route serves the calling run's skills,
    pinned for it (:func:`SkillsBackend`), and whose default is ``backend`` — a Deep Agents
    backend, or ``sandbox()`` — else the graph's state:
    ``create_deep_agent(model, **deep_agent(sandbox(), skills=src))``. Given none, the route
    is empty: Deep Agents' own prompt says it has no skills yet."""
    from deepagents.backends import CompositeBackend, StateBackend  # noqa: PLC0415 - extra

    found = given_set(skills)
    if isinstance(backend, SandboxSource):
        backend = backend.deep_agent()["backend"]
    default = backend if backend is not None else StateBackend()
    route = SkillsBackend()
    if found is not None:
        setattr(route, CARRIED, found)
    routes = {SKILLS_ROOT: route}
    return {"backend": CompositeBackend(default=default, routes=routes), "skills": [SKILLS_ROOT]}


# --------------------------------------------------------------------------- Deep Agents
#: The files one call of :class:`SkillsBackend` serves (Deep Agents' ``StateBackend`` reads them).
_FILES: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "trellis_skill_files", default=None
)
#: Said by a synchronous call (a graph run with ``invoke``).
ASYNC_ONLY: Final = "the skills backend runs in a graph run asynchronously (ainvoke)"
READ_ONLY: Final = "the skills are read-only: write your files elsewhere"


def _file(content: str) -> dict[str, Any]:
    from deepagents.backends.utils import create_file_data  # noqa: PLC0415 - its extra

    return dict(create_file_data(content))


def _make_backend_class() -> type:
    from deepagents.backends import StateBackend  # noqa: PLC0415 - its extra
    from deepagents.backends.protocol import (  # noqa: PLC0415
        DeleteResult,
        EditResult,
        FileUploadResponse,
        WriteResult,
    )

    class _SkillsBackend(StateBackend):
        """The pinned skills as Deep Agents files, read-only: ``/<name>/SKILL.md`` (front
        matter and body) and ``/<name>/<file>`` — Deep Agents' ``StateBackend`` reading them,
        one call's files at a time."""

        def __init__(self) -> None:
            super().__init__()

        def _read_files(self) -> dict[str, Any]:
            files = _FILES.get()
            if files is None:
                raise ConfigurationError(ASYNC_ONLY)
            return files

        def _send_files_update(self, update: dict[str, Any]) -> None:
            raise ToolError(READ_ONLY, source="tools")

        async def _files(self, names: Sequence[str] | None, *, contents: bool) -> dict[str, Any]:
            """The files of ``names`` (``None``: every skill's): their paths, and with
            ``contents`` their text; a skill that cannot be read is left out, and a run given
            no skills has none."""
            skills = _of_run()
            if skills is None:
                return {}
            pinned = await skills.pinned()
            chosen = list(pinned) if names is None else [n for n in names if n in pinned]
            semaphore = asyncio.Semaphore(LOADS_AT_ONCE)

            async def one(name: str) -> dict[str, Any]:
                async with semaphore:
                    try:
                        doc = await skills.document(name)
                        found = {f"/{name}/{SKILL_MD}": await skills.full_text(name)}
                        for path in doc.files:
                            found[f"/{name}/{path}"] = (
                                await skills.read_file(name, path) if contents else ""
                            )
                    except ToolError:
                        return {}
                return {path: _file(text) for path, text in found.items()}

            return {
                k: v for part in await asyncio.gather(*map(one, chosen)) for k, v in part.items()
            }

        @contextmanager
        def _serving(self, files: dict[str, Any]) -> Iterator[None]:
            token = _FILES.set(files)
            try:
                yield
            finally:
                _FILES.reset(token)

        async def als(self, path: str) -> Any:
            names = _names_in(path)
            if names is None:  # the root: one folder per skill, as the slot lists them
                skills = _of_run()
                listed = await skills.in_slot() if skills is not None else {}
                files = {f"/{n}/{SKILL_MD}": _file("") for n in listed}
            else:
                files = await self._files(names, contents=False)
            with self._serving(files):
                return self.ls(path)

        async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
            names = _names_in(file_path) or []
            files = await self._files(names, contents=True)
            told = ""
            for name in names:  # the model's own read: the sandbox holds the skill from now
                if f"/{name}/{SKILL_MD}" in files:
                    told += await _first_read(current(), name)
            with self._serving(files):
                found = self.read(file_path, offset, limit)
            return f"{found}{told}" if isinstance(found, str) else found

        async def adownload_files(self, paths: list[str]) -> Any:
            names = sorted({n for p in paths for n in _names_in(p) or []})
            with self._serving(await self._files(names, contents=True)):
                return self.download_files(paths)

        async def agrep(
            self,
            pattern: str,
            path: str | None = None,
            glob: str | None = None,
            *,
            max_count: int | None = None,
        ) -> Any:
            with self._serving(await self._files(None, contents=True)):
                return self.grep(pattern, path, glob, max_count=max_count)

        async def aglob(self, pattern: str, path: str | None = None) -> Any:
            with self._serving(await self._files(None, contents=False)):
                return self.glob(pattern, path)

        async def awrite(self, file_path: str, content: str) -> Any:
            return WriteResult(error=READ_ONLY)

        async def aedit(self, file_path: str, *args: Any, **kwargs: Any) -> Any:
            return EditResult(error=READ_ONLY)

        async def adelete(self, file_path: str) -> Any:
            return DeleteResult(error=READ_ONLY)

        async def aupload_files(self, files: list[tuple[str, bytes]]) -> Any:
            return [FileUploadResponse(path=p, error="permission_denied") for p, _ in files]

    return _SkillsBackend


def _names_in(path: str) -> list[str] | None:
    """The skill a path is in (``None``: the root, every skill)."""
    parts = [p for p in PurePosixPath("/" + path.lstrip("/")).parts[1:] if p]
    return [parts[0]] if parts else None


_BACKEND: type | None = None


def _of_run() -> SkillSet | None:
    """The calling run's skills: its agent's (``deep_agent(skills=)``, :func:`give`)."""
    runtime = current()
    return runtime.agent.skills if runtime is not None else None


def SkillsBackend() -> Any:
    """A Deep Agents backend serving the calling run's skills (read-only), built on its
    ``StateBackend``: the route :func:`deep_agent` gives a graph."""
    global _BACKEND  # noqa: PLW0603 - the class is built once Deep Agents is imported
    if _BACKEND is None:
        _BACKEND = _make_backend_class()
    return _BACKEND()


def serves_skills(backend: Any) -> bool:
    """Whether ``backend`` is a skills backend (:func:`SkillsBackend`): its files are the
    store's skills, read-only — not the graph's state, though it reads them as Deep Agents'
    ``StateBackend`` reads that."""
    return _BACKEND is not None and isinstance(backend, _BACKEND)


# --------------------------------------------------------------------------- Claude
class ClaudeSkills(dict[str, str]):
    """A Claude local plugin (``{"type": "local", "path": ...}``) the harness fills with the
    run's pinned skills before each query (:func:`for_run`): until then its path is empty."""

    def __init__(self, skills: SkillSet) -> None:
        super().__init__(type="local", path="")
        self.skills = skills


async def write_plugin(skills: SkillSet, root: Path, listed: int | None = None) -> None:
    """``skills`` of the run, as its slot lists them (:meth:`SkillSet.in_slot`), as a Claude
    plugin at ``root`` (:func:`plugin_files`)."""
    files = await plugin_files(skills, listed)
    await asyncio.to_thread(write_files, root, files)


async def plugin_files(skills: SkillSet, listed: int | None = None) -> dict[str, bytes]:
    """``skills`` of the run, as its slot lists them (:meth:`SkillSet.in_slot`), as the files
    of a Claude plugin, by path: ``.claude-plugin/plugin.json`` and ``skills/<name>/SKILL.md``
    with its files (for an agent that lists ``listed`` characters of a description, its front
    matter as :meth:`Chosen.skill_md` writes it). A skill that cannot be read is left out
    (said as a warning)."""
    pinned = await skills.in_slot()
    manifest = {"name": PLUGIN, "description": "Skills served by Trellis", "version": "1.0.0"}
    written = {".claude-plugin/plugin.json": json.dumps(manifest).encode()}
    for name in pinned:
        try:
            files = await skills.files_of(name, listed=listed)
        except ToolError:
            continue
        written |= {f"skills/{name}/{path}": data for path, data in files.items()}
    return written


def write_files(root: Path, files: Mapping[str, bytes]) -> None:
    """``files``, by path, written under ``root`` as their bytes; one that runs by its path
    (:func:`runnable`) made runnable."""
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if runnable(data):
            target.chmod(target.stat().st_mode | 0o111)


async def for_query(plugins: Sequence[Any], *, conversation: bool) -> tuple[list[Any], list[Path]]:
    """``plugins`` with each :class:`ClaudeSkills` written for a query: a conversation's
    turn's in the folder of its set of skills (:func:`for_conversation`), any other run's in a
    folder of the run's own (:func:`for_run`); and the folders the query lets go of when it
    ends (:func:`removed`)."""
    return await (for_conversation(plugins) if conversation else for_run(plugins))


async def for_run(plugins: Sequence[Any]) -> tuple[list[Any], list[Path]]:
    """``plugins`` with each :class:`ClaudeSkills` written for the run in a folder of the
    run's own (:func:`_run_folder`), and the folders to remove when the query ends
    (:func:`removed`)."""
    made: list[Path] = []
    given: list[Any] = []
    for n, plugin in enumerate(plugins):
        if not isinstance(plugin, ClaudeSkills):
            given.append(plugin)
            continue
        root = _run_folder(n)
        made.append(root)
        await write_plugin(plugin.skills, root)
        given.append({"type": "local", "path": str(root)})
    return given, made


def _run_folder(n: int) -> Path:
    """The folder the run's ``n``-th plugin is written in, made empty and its owner's alone:
    the same path for every query of the run. Claude's session holds the paths of the skill
    files it was shown, and a run resumed after a pause continues that session — on any worker:
    the path is the run's, not the process's."""
    runtime = current()
    assert runtime is not None  # the adapter writes them inside the run it works for
    root = Path(tempfile.gettempdir()) / f"{RUN_FOLDER}{stable_id(runtime.run_id, n)}"
    shutil.rmtree(root, ignore_errors=True)  # an earlier query's that a crash left
    root.mkdir(mode=0o700)
    return root


@dataclass(slots=True)
class _Held:
    """A plugin folder of a set of skills (:func:`for_conversation`): how many hold it — a
    query under way, a live process started with it (:func:`held`) — and its writing."""

    count: int
    writing: asyncio.Future[None]


#: The plugin folders written for conversations' turns in this process, by path: each removed
#: when the last that holds it lets go (:func:`removed`).
_HELD: dict[Path, _Held] = {}


async def for_conversation(plugins: Sequence[Any]) -> tuple[list[Any], list[Path]]:
    """``plugins`` with each :class:`ClaudeSkills` in the folder of its set of skills
    (:func:`set_folder`): a conversation's turns that pin the same skills are given the same
    plugin, so the live process an earlier turn started with it serves them (its options are
    the same) and goes on reading it after the turn (:func:`held`). Written once, while
    anything holds it; and the folders this query holds, to let go of when it ends
    (:func:`removed`)."""
    holding: list[Path] = []
    given: list[Any] = []
    try:
        for plugin in plugins:
            if not isinstance(plugin, ClaudeSkills):
                given.append(plugin)
                continue
            files = await plugin_files(plugin.skills)
            root = set_folder(RUN_FOLDER, files)
            await hold(root, functools.partial(_fresh, files=files))
            holding.append(root)
            given.append({"type": "local", "path": str(root)})
    except BaseException:
        removed(holding)
        raise
    return given, holding


def set_folder(prefix: str, *parts: object) -> Path:
    """The folder, in this process, of a set of skills (``parts``: what it holds and what else
    it is made of): named by them (the same skills, the same path) and by the process, which
    alone makes and removes it."""
    content = json.dumps(parts, sort_keys=True, default=_part)
    return Path(tempfile.gettempdir()) / f"{prefix}{stable_id(os.getpid(), content)}"


def _part(value: bytes) -> str:
    """A file's bytes, as a folder is named by them: their digest (JSON writes no bytes)."""
    return digest(value)


async def hold(root: Path, make: Callable[[Path], None]) -> None:
    """``root`` held by the caller, made by ``make`` (in a thread) when nothing held it: once
    it is made, whoever makes it; removed when the last that holds it lets go (:func:`removed`,
    the caller's to call — here too when its making fails or is left)."""
    found = _HELD.get(root)
    if found is None:
        found = _HELD[root] = _Held(0, asyncio.ensure_future(asyncio.to_thread(make, root)))
    found.count += 1
    try:
        await asyncio.shield(found.writing)
    except BaseException:
        removed([root])
        raise


def _fresh(root: Path, *, files: Mapping[str, bytes]) -> None:
    """``files`` written at ``root``, made empty and its owner's alone."""
    shutil.rmtree(root, ignore_errors=True)  # a process of this id's that a crash left
    root.mkdir(mode=0o700)
    write_files(root, files)


def held(folders: Sequence[Path]) -> None:
    """``folders`` (:func:`for_conversation`'s, held by the query that wrote them) are held
    by a live process started with them too: kept until it lets go of them (:func:`removed`)."""
    for folder in folders:
        _HELD[folder].count += 1


def removed(folders: Sequence[Path]) -> None:
    """``folders`` let go of: a run's own removed; a set's once nothing holds it any more —
    one let go of while it is written stays the set's until its writing ended (one thread at
    a time writes or removes it: a query that comes meanwhile waits for that writing)."""
    for folder in folders:
        found = _HELD.get(folder)
        if found is not None:
            found.count -= 1
            if found.count > 0:
                continue
            if not found.writing.done():  # decided once it is written
                found.writing.add_done_callback(functools.partial(_unheld, folder, found))
                continue
            del _HELD[folder]
        shutil.rmtree(folder, ignore_errors=True)


def _unheld(folder: Path, held: _Held, _: object) -> None:
    """``folder``, let go of while it was written, removed now it is — unless held again."""
    if _HELD.get(folder) is held and held.count == 0:
        del _HELD[folder]
        shutil.rmtree(folder, ignore_errors=True)


# --------------------------------------------------------------------------- tools
#: What :data:`LIST_SKILLS` and :data:`LOAD_SKILL` declare of their results: reference data
#: (``tools.base.STATIC``) — a run reads the versions it pinned, an edit applies from the next
#: run, which is told its listing again — so an earlier turn's skill is never called a value
#: that changes, with the advice to read it again.
REFERENCE: Final[dict[str, Any]] = {FRESHNESS: STATIC}


class SkillTools:
    """:data:`LIST_SKILLS` and :data:`LOAD_SKILL` as a tool source: ``skills``' (a run whose
    framework's slot lists only some, :func:`told`), else the calling run's (its agent's): the
    tools a run with no skills slot is given, and those bound to a graph or an agent before any
    run (``trellis.skills.tools``, ``trellis.skills.function_tools``), which carry the agent's
    skills to the harness (``carried``) and read the run's."""

    def __init__(self, skills: SkillSet | None = None, *, carried: SkillSet | None = None) -> None:
        self.skills = skills
        #: the skills of the agent these tools are bound to (:func:`tools`): how the harness
        #: finds them when it wraps the agent (:func:`carried_by_tool`)
        self.carried = carried

    async def resolve(self) -> list[Tool]:
        return self.tools()

    def tools(self) -> list[Tool]:
        """The two tools."""
        listing = ToolSpec(
            name=LIST_SKILLS,
            description=(
                "List the skills you can load: each one's name and what it is for; with query, "
                "the ones it is about first; with pattern, only those whose name or what it is "
                "for it finds."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "what the skill is for (optional)"},
                    "pattern": {
                        "type": "string",
                        "description": (
                            "a regular expression (Python's, any case) searched in each "
                            "skill's name and what it is for, e.g. 'supplier' or "
                            "'^stock-|reorder' (optional)"
                        ),
                    },
                    "page": {"type": "integer", "description": "a later page (optional)"},
                },
            },
            side_effects="read",
            **REFERENCE,
        )
        loading = ToolSpec(
            name=LOAD_SKILL,
            description=(
                "Read a skill's instructions (its SKILL.md) and the files it has; with path, "
                "one of its files."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "the skill's name"},
                    "path": {"type": "string", "description": "a file it lists (optional)"},
                },
                "required": ["name"],
            },
            side_effects="read",
            **REFERENCE,
        )
        return [
            Tool(listing, self._list),
            Tool(loading, self._load),
        ]

    def of_run(self) -> SkillSet | None:
        """The skills these tools read: their own, else those of the agent they are bound to (one
        of a team carries its own), else the calling run's."""
        if self.skills is not None or self.carried is not None:
            return self.skills or self.carried
        runtime = current()
        return runtime.agent.skills if runtime is not None else None

    def _set(self) -> SkillSet:
        found = self.of_run()
        if found is None:
            raise ToolError(NO_SKILLS, source="tools")
        return found

    async def _list(self, args: dict[str, Any]) -> str:
        found = self.of_run()
        chosen = list((await found.pinned()).values()) if found is not None else []
        query = str(args.get("query") or "")
        pattern = str(args.get("pattern") or "")
        page = max(int(args.get("page") or 1), 1)
        if pattern:
            chosen = await asyncio.to_thread(matching, chosen, pattern)
            if not chosen:
                return f"no skill's name or what it is for matches {pattern!r}"
        shown, rest = paged([line(c) for c in (ranked(chosen, query) if query else chosen)], page)
        if rest:
            shown.append(NEXT_PAGE.format(more=rest, page=page + 1))
        return "\n".join(shown) or ("no skills" if page == 1 else f"no page {page}")

    async def _load(self, args: dict[str, Any]) -> str:
        skills = self._set()
        # as Claude Code names a skill of the harness's plugin (``trellis:<name>``)
        name, path = str(args["name"]).removeprefix(f"{PLUGIN}:"), args.get("path")
        if path:
            found = await skills.read_file(name, str(path))
            read_skill(current(), name)
            return found
        doc = await skills.document(name)
        listed = "".join(f"\n- {f}" for f in doc.files)
        files = f"\n\nFiles ({LOAD_SKILL}(name, path)):{listed}" if listed else ""
        text = await skills.full_text(name)
        runtime = current()
        told = await _first_read(runtime, name)
        held = listed and holds_skills(runtime)
        there = IN_SANDBOX.format(folder=f"{SKILLS_ROOT}{name}") if held else ""
        return f"{text}{files}{there}{told}"


async def _first_read(runtime: Runtime | None, name: str) -> str:
    """Skill ``name`` read by ``runtime``'s model (``sandbox.read_skill``) and, the first time
    in the run, what it is told of the user's run that used it last
    (``own_runs.skill_note``)."""
    first = runtime is not None and name not in skills_read(runtime)
    read_skill(runtime, name)
    return await own_runs.skill_note(runtime, name) if first else ""


def _behind(run: Any) -> SkillTools | None:
    """The harness's skill tools a tool's function is, wraps or closes over: the function
    itself (a bound method of :class:`SkillTools`), one a decorator kept (``__wrapped__``), a
    ``partial``'s or one it binds, or one its closure holds (as itself, a bound method or a
    :class:`Tool`) -
    an application that wraps ``load_skill`` to add something of its own still reads the
    harness's skills."""
    for _ in range(8):  # a few layers of wrapping: never a loop
        if run is None:
            return None
        held = [run, *_closed_over(run), *_bound_with(run)]
        for value in held:
            for candidate in (value, getattr(value, "run", None)):
                owner = candidate if isinstance(candidate, SkillTools) else None
                owner = owner or getattr(candidate, "__self__", None)
                if isinstance(owner, SkillTools):
                    return owner
        run = getattr(run, "__wrapped__", None) or getattr(run, "func", None)
    return None


def _bound_with(run: Any) -> list[Any]:
    """What a ``partial`` binds: its positional and keyword arguments."""
    args, keywords = getattr(run, "args", None), getattr(run, "keywords", None)
    bound = list(args) if isinstance(args, tuple) else []
    return [*bound, *(keywords.values() if isinstance(keywords, dict) else ())]


def _closed_over(run: Any) -> list[Any]:
    """What ``run``'s closure holds (an empty cell is skipped)."""
    out: list[Any] = []
    for cell in getattr(run, "__closure__", None) or ():
        try:
            out.append(cell.cell_contents)
        except ValueError:
            continue
    return out


async def told(runtime: Runtime) -> list[Tool]:
    """The run told its skills with its context, where its framework has no skills slot (it
    is offered :data:`LOAD_SKILL`): :data:`NOTE`, then each one's name and what it is for —
    the listing a framework's own slot puts in the model's instructions itself (Deep Agents,
    Claude, Kimi, the OpenAI sandbox agent), so a task a skill covers finds it without a
    listing call first. Where the harness moves the context into the user's message (a
    LangGraph agent with its middleware: ``ReAct``), the listing is said after the
    instructions instead (``Runtime.skills_said``, ``middleware._skills_after``): never beside
    the question. At most :data:`LISTING_CHARS` of lines (:meth:`SkillSet.listed`: by name,
    whatever the request's words), then every other one by name (:data:`MORE`), so the model
    sees each skill and picks for itself.

    Where the skills given once for the agent are in its framework's slot and the slot lists
    only some (:meth:`SkillSet.in_slot`: an OpenAI sandbox agent's ``Skills``), the run is
    told the others' names and gets the two tools for them — returned, to be added to the
    run's tools (:data:`REST`). A slot that lists every skill its own way (Claude Code's
    plugin, Kimi Code's skills folder, a Deep Agent's route) is left to do so: nothing is
    added.

    The skills are those behind either tool (:func:`_behind`): an application that keeps the
    harness's ``list_skills`` and wraps ``load_skill`` in a tool of its own - to log the
    load, to add a line - is told as one that wraps neither. A run with no skill is told
    nothing; so is one whose ``load_skill`` has nothing of the harness's behind it (the name,
    not the tool), and that is logged: its skills are listed only when the model asks. A run
    whose agent's skills go through the two tools (``Agent._skills_by_tool``) and has neither
    is a :class:`ConfigurationError` (:data:`REMOVED`): never a run that lost them unsaid."""
    runtime.skills_said = None
    tools = [t for name in (LOAD_SKILL, LIST_SKILLS) if (t := runtime.toolbox.get(name))]
    behind = next((s for t in tools if (s := _behind(t.run)) is not None), None)
    if behind is None and tools:
        log.info("skills.not_told: %s is the agent's own tool", tools[0].name)
    if behind is not None:
        said, added = await _listing(behind), []
    elif tools:
        return []
    elif runtime.agent._skills_by_tool:
        raise ConfigurationError(f"{runtime.agent.id}: {REMOVED}")
    else:
        said, added = await _rest(runtime)
    if not said:
        return []
    add_context(runtime, said)
    runtime.skills_said = said  # said after the instructions where the context is moved
    return added


async def listing_for(runtime: Runtime, runs: Iterable[Any]) -> str | None:
    """The listing an agent of a team is told, by what its tools run (``runs``): that of the
    skills it carries itself, the run's (:func:`told`) where the harness gave it the skill
    tools, ``None`` for one offered neither."""
    behind = next((s for run in runs if (s := _behind(run)) is not None), None)
    if behind is None:
        return None
    return runtime.skills_said if behind.carried is None else await _listing(behind)


def apart(context: str, listing: str | None) -> str:
    """``context`` without the run's skills ``listing`` (:func:`told`: ``Runtime.skills_said``),
    for an adapter that says the listing after the instructions and moves the rest of the
    context into the user's message: the listing is never beside the question."""
    if not listing or listing not in context:
        return context
    before, _, rest = context.partition(listing)
    return "\n\n".join(part for part in (before.strip(), rest.strip()) if part)


async def _listing(tools: SkillTools) -> str | None:
    """:data:`NOTE` and the skills ``tools`` read, as :meth:`SkillSet.listed` shows them,
    then the others by name (:data:`MORE`); ``None`` for none."""
    source = tools.of_run()
    shown, others = await source.listed() if source is not None else ([], [])
    if not shown:
        return None
    more = [MORE.format(names=name_list(others))] if others else []
    return "\n".join([NOTE, *map(line, shown), *more])


async def _rest(runtime: Runtime) -> tuple[str | None, list[Tool]]:
    """:data:`REST` and the skill tools, where the skills given once for the run's agent are
    in its framework's slot and the slot lists only some (:meth:`SkillSet.in_slot`); nothing
    where the slot lists every one its own way (``Adapter.lists_every_skill``)."""
    given = runtime.agent.skills
    if given is None or runtime.agent.adapter.lists_every_skill:
        return None, []
    _, others = await given.listed()
    if not others:
        return None, []
    # the framework's own load_skill (an SDK's Skills) is used as it is, by its argument: the
    # harness's of the same name would hide behind it; list_skills it has no equivalent of
    own = runtime.native.get(LOAD_SKILL)
    added = [t for t in await SkillTools(given).resolve() if own is None or t.name != LOAD_SKILL]
    runtime.toolbox.update({t.name: t for t in added})
    argument = "name" if own is None else _argument(own)
    return REST.format(names=name_list(others), argument=argument), added


def _argument(spec: ToolSpec) -> str:
    """The argument a framework's own ``load_skill`` takes a skill's name by: its schema's
    first required one, else its first."""
    schema = spec.input_schema or {}
    names = [*schema.get("required", ()), *schema.get("properties", {})]
    return str(names[0]) if names else "name"


# --------------------------------------------------------------------------- built-in sources
class DirectorySource:
    """``SKILL.md`` folders on this machine (:func:`directory`), read at each listing: what is
    on disk now. A version is the front matter's (``version``, ``metadata.version``), else the
    folder's content digest; an allow-list (``tenants:``, ``users:``) limits who has it."""

    def __init__(self, path: str | os.PathLike[str], *, level: Level = "platform") -> None:
        self.root = Path(path)
        if not self.root.is_dir():
            raise ConfigurationError(f"skills.directory({str(self.root)!r}): no such folder")
        self.level: Level = level

    @property
    def label(self) -> str:
        return f"directory({self.root})"

    async def list(self, scope: Scope) -> list[SkillInfo]:
        return await asyncio.to_thread(self._list, scope)

    async def changed_since(self, scope: Scope, cursor: datetime) -> bool:
        """Whether a file or folder of it was written, added or removed since ``cursor``: a
        look at their times, not a read of each ``SKILL.md`` (a folder of thousands is listed
        for every run)."""
        return await asyncio.to_thread(self._changed_since, cursor.timestamp())

    def _changed_since(self, at: float) -> bool:
        return any(p.stat().st_mtime >= at for p in (self.root, *self.root.rglob("*")))

    async def load(self, name: str, version: str, scope: Scope) -> SkillDoc:
        meta, doc = await asyncio.to_thread(self._read, name)
        if meta["version"] != version:
            raise NotFound(f"{name} is version {meta['version']} on disk now, not {version}")
        return doc

    async def read_file(self, name: str, version: str, path: str, scope: Scope) -> str:
        data = await self.read_bytes(name, version, path, scope)
        return data.decode("utf-8", errors="replace")

    async def read_bytes(self, name: str, version: str, path: str, scope: Scope) -> bytes:
        meta, doc = await asyncio.to_thread(self._read, name)
        file = inside(self.root / name, path)
        if meta["version"] != version or file is None or path not in doc.files:
            raise NotFound(f"{name} {version} has no file {path!r} on disk now")
        return await asyncio.to_thread(file.read_bytes)

    def _list(self, scope: Scope) -> list[SkillInfo]:
        found: list[SkillInfo] = []
        for folder in sorted(p for p in self.root.iterdir() if (p / SKILL_MD).is_file()):
            try:
                meta, _ = self._read(folder.name)
            except ConfigurationError as exc:
                log.warning("%s: skipped (%s)", folder / SKILL_MD, exc)
                continue
            if allowed(meta, scope):
                found.append(
                    SkillInfo(folder.name, meta["description"], meta["version"], level=self.level)
                )
        return found

    def _read(self, name: str) -> tuple[dict[str, Any], SkillDoc]:
        folder = inside(self.root, name)
        if folder is None or not (folder / SKILL_MD).is_file():
            raise NotFound(f"no skill folder {name!r}")
        raw = (folder / SKILL_MD).read_bytes()
        where = str(folder / SKILL_MD)
        meta, body = front_matter(raw.decode("utf-8", errors="replace"), where=where)
        if meta.get("name") != name:
            raise ConfigurationError(f"{where}: its front matter's name must be {name!r}")
        if not isinstance(meta.get("description"), str) or not meta["description"]:
            raise ConfigurationError(f"{where}: its front matter has no description")
        listed = (p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
        files = sorted(p for p in listed if p != SKILL_MD and inside(folder, p) is not None)
        extra = meta.get("metadata")
        version = meta.get("version") or (extra.get("version") if isinstance(extra, dict) else None)
        meta["version"] = str(
            version or digest(raw, *(p.encode() + (folder / p).read_bytes() for p in files))
        )
        return meta, SkillDoc(body.strip(), tuple(files))


def directory(path: str | os.PathLike[str], *, level: Level = "platform") -> SkillSet:
    """``<name>/SKILL.md`` folders (front matter ``name``, ``description``; optionally
    ``version``, ``tenants``, ``users``) and their files, as skills kept at ``level``."""
    return SkillSet([DirectorySource(path, level=level)])


class BifrostSource:
    """The gateway's skills repository (``bifrost_sdk.admin.skills``): platform-wide, one
    version served at a time, any published version loaded; a file only of the served version
    (the gateway serves no other). An allow-list in a skill's extra front matter (``tenants``,
    ``users``) limits who has it."""

    def __init__(self, admin: Admin | None = None) -> None:
        self.given = admin

    @property
    def label(self) -> str:
        return BIFROST

    def _admin(self) -> Admin:
        if self.given is not None:
            return self.given
        runtime = current()
        gateway = runtime.agent.harness.gateway if runtime is not None else None
        if gateway is None:
            raise ConfigurationError("skills.bifrost(): set LLM_GATEWAY=bifrost, or pass admin=")
        return gateway.admin

    async def list(self, scope: Scope) -> list[SkillInfo]:
        return [
            SkillInfo(s.name, s.description, s.version, s.updated_at)
            for s in await self._admin().skills.list()
            if allowed(s.extra_frontmatter, scope)
        ]

    async def load(self, name: str, version: str, scope: Scope) -> SkillDoc:
        found = await self._admin().skills.find(name, version)
        if found is None:
            raise NotFound(f"the gateway has no skill {name!r}")
        return SkillDoc(found.body, tuple(f.path for f in found.files))

    async def read_file(self, name: str, version: str, path: str, scope: Scope) -> str:
        data = await self.read_bytes(name, version, path, scope)
        return data.decode("utf-8", errors="replace")

    async def read_bytes(self, name: str, version: str, path: str, scope: Scope) -> bytes:
        admin = self._admin()
        served = [s.version for s in await admin.skills.list(search=name) if s.name == name]
        if served != [version]:
            now = served[0] if served else "none"
            raise NotFound(f"the gateway serves files of version {now} only")
        return await admin.skills.read_file(name, path)


def bifrost(admin: Admin | None = None) -> SkillSet:
    """The gateway's skills repository: through the harness's gateway (``LLM_GATEWAY=bifrost``) in a
    run, else ``admin`` (``bifrost_sdk.admin.Admin``)."""
    return SkillSet([BifrostSource(admin)])


class LangfuseSource:
    """Langfuse prompts tagged ``tag``, as skills: the version labelled ``label`` (read again
    every ``ttl`` seconds; the last read stands while Langfuse is down), its text the body,
    its ``config.description`` (else its first line) the description. Platform-wide, no
    files."""

    def __init__(
        self,
        client: telemetry.Langfuse | None = None,
        *,
        tag: str = "skill",
        label: str = "production",
        ttl: float = TTL_SECONDS,
    ) -> None:
        self.client = client
        self.tag = tag
        self.served = label
        self._kept: Kept[str, dict[str, Any]] = Kept(
            self._labelled,
            what=lambda name: f"the Langfuse prompt {name!r}",
            ttl=ttl,
            retry=RETRY_SECONDS,
        )

    @property
    def label(self) -> str:
        return "Langfuse"

    def _client(self) -> telemetry.Langfuse:
        if self.client is None:
            self.client = telemetry.Langfuse.of()
        if self.client is None:
            raise ConfigurationError(
                "skills.langfuse(): set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or pass "
                "client="
            )
        return self.client

    async def _labelled(self, name: str) -> dict[str, Any] | None:
        return await self._client().prompt(name, label=self.served)

    async def list(self, scope: Scope) -> list[SkillInfo]:
        found: list[SkillInfo] = []
        for listed in await self._client().prompts(tag=self.tag):
            prompt = await self._kept.get(str(listed["name"]))
            if prompt is not None:
                found.append(
                    SkillInfo(prompt["name"], _description(prompt), str(prompt["version"]))
                )
        return found

    async def load(self, name: str, version: str, scope: Scope) -> SkillDoc:
        prompt = await self._client().prompt(name, version=int(version))
        if prompt is None:
            raise NotFound(f"Langfuse has no prompt {name!r} version {version}")
        return SkillDoc(_prompt_text(prompt))

    async def read_file(self, name: str, version: str, path: str, scope: Scope) -> str:
        raise NotFound("a Langfuse skill has no files")


def _prompt_text(prompt: Mapping[str, Any]) -> str:
    body = prompt.get("prompt")
    if isinstance(body, list):  # a chat prompt: its messages' contents
        return "\n\n".join(str(m.get("content", "")) for m in body if isinstance(m, dict))
    return str(body or "")


def _description(prompt: Mapping[str, Any]) -> str:
    config = prompt.get("config")
    given = config.get("description") if isinstance(config, dict) else None
    if isinstance(given, str) and given:
        return given
    return next(
        (line for line in _prompt_text(prompt).splitlines() if line.strip()), prompt["name"]
    )


def langfuse(
    client: telemetry.Langfuse | None = None, *, tag: str = "skill", label: str = "production"
) -> SkillSet:
    """Langfuse prompts tagged ``tag`` as skills, the version labelled ``label`` (Langfuse's
    keys from its own variables, unless ``client`` is given)."""
    return SkillSet([LangfuseSource(client, tag=tag, label=label)])


__all__ = [
    "LEVELS",
    "SKILLS_ROOT",
    "Chosen",
    "Scope",
    "SkillDoc",
    "SkillInfo",
    "SkillSet",
    "SkillSource",
    "bifrost",
    "combine",
    "deep_agent",
    "directory",
    "langfuse",
]
