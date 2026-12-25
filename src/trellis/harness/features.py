"""What a wrapped agent does around every run, and the one switch that turns parts of it off:
``without=`` — on ``h.wrap`` for every run of the agent, on ``agent.run``/``stream``/``start``
for one run (added to the agent's). Everything configured is on unless named here; nothing
else is a setting. Ten names, each one part (:data:`NAMES`):

* ``memory`` — the memory context pushed, the memory tools, the records, the tool hints;
* ``recall`` — what memory ranks for the request (memories, document passages, graph facts,
  earlier conversations' answers), attached to the prompt: without it the context carries
  what stands for the user whatever is asked (their profile, the rules and preferences
  that apply, the conversation, the learned skills, the tool hints) and the model searches
  memory itself, when the request needs it (``memory_search``) — the choice for an agent
  that should read memory the way it reads a file, on demand;
* ``tool_search`` — the tool hints (the tools that fit, named in the context: none is taken
  away) and the memory service's ``tool_search`` tool; and, in a run without that one, the
  harness's own ``tool_search`` over the tools a model's window holds back
  (``middleware.FitWindow``), which ``memory`` leaves on;
* ``mcp`` — the gateway's MCP tools, and Code Mode, whose scripts reach them;
* ``code_mode`` — Code Mode alone;
* ``grounding`` — the check of an answer against the context it was given;
* ``judges`` — the online judges;
* ``runs`` — the agent's own tools over the run store: the ones a user schedules tasks with in
  chat (``schedules.py``) and ``list_runs``, their runs in any chat (``own_runs.py``). The run
  store stays: runs are kept, resumed and listed through the API, and schedules already set
  still fire;
* ``ask`` — ``ask_user``, the model's question to the person, as a chat front end's run is
  offered it by itself (``tools/ask.py``; a tool the agent declares stays);
* ``code`` — the shell the harness gives an agent by itself, in a working folder of the run's
  own (``sandbox.code_for``: ``ReAct``'s ``execute``, else ``sandbox_exec``) — its per-agent
  switch, as Claude Code's ``disallowed_tools`` is its own shell's; a shell or sandbox the
  agent brings stays.

A run's own ``without=`` is kept with its record (``RunStart.metadata``, as the parts it covers),
so every attempt — a resume, a worker's after a crash — and every child run it starts works
without the same.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final, Literal, cast, get_args

from trellis.contracts import ConfigurationError, RunRecord

#: What ``without=`` names.
Name = Literal[
    "memory",
    "recall",
    "tool_search",
    "mcp",
    "code_mode",
    "grounding",
    "judges",
    "runs",
    "ask",
    "code",
]
#: The parts of the harness's work a run asks about (``Runtime.uses``): what the names cover.
Feature = Literal[
    "memory_push",
    "memory_recall",
    "memory_pull",
    "records",
    "hints",
    "tool_search",
    "tool_finder",
    "mcp",
    "code_mode",
    "grounding",
    "judges",
    "runs",
    "ask",
    "code",
]
#: The names, in the order they are said.
NAMES: Final[tuple[str, ...]] = get_args(Name)
#: The parts each name turns off.
COVERS: Final[dict[str, tuple[Feature, ...]]] = {
    "memory": ("memory_push", "memory_recall", "memory_pull", "records", "hints", "tool_search"),
    "recall": ("memory_recall",),
    "tool_search": ("hints", "tool_search", "tool_finder"),
    "mcp": ("mcp", "code_mode"),
    "code_mode": ("code_mode",),
    "grounding": ("grounding",),
    "judges": ("judges",),
    "runs": ("runs",),
    "ask": ("ask",),
    "code": ("code",),
}
#: The parts of the memory service's agent tools (``Harness.pull_tools``): its pull tools and
#: ``tool_search``.
MEMORY_TOOLS: Final[frozenset[Feature]] = frozenset({"memory_pull", "tool_search"})
#: The ``RunStart.metadata`` key a run's own ``without=`` is kept under (as the parts).
WITHOUT: Final = "without"


def features(names: Iterable[str]) -> frozenset[Feature]:
    """``without=`` checked, each name as the parts it turns off; a name that is not one of
    :data:`NAMES` is refused (``ConfigurationError``, naming them)."""
    named = list(names)
    unknown = [name for name in named if name not in COVERS]
    if unknown:
        raise ConfigurationError(
            f"without= names no feature {', '.join(map(repr, unknown))}: the features are "
            f"{', '.join(NAMES)}"
        )
    return frozenset(f for name in named for f in COVERS[name])


def run_without(record: RunRecord) -> frozenset[Feature]:
    """The parts a run turned off itself (its ``without=``, kept with its record): those there
    are (:func:`gone` for the rest)."""
    known: tuple[str, ...] = get_args(Feature)
    kept = [f for f in record.metadata.get(WITHOUT, ()) if f in known]
    return frozenset(cast("list[Feature]", kept))


def gone(record: RunRecord) -> ConfigurationError | None:
    """The error a run ends with that was stored without a part there is no more (an earlier
    version's): it cannot be run as it was asked to be, and is not run otherwise unsaid."""
    unknown = [f for f in record.metadata.get(WITHOUT, ()) if f not in get_args(Feature)]
    if not unknown:
        return None
    return ConfigurationError(
        f"run {record.run_id} was started without {', '.join(map(repr, unknown))}, which this "
        "version cannot turn off: start it again without that name"
    )
