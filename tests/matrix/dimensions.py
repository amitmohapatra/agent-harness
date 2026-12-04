"""The SELECTION dimension: what a user turns on (``SWITCHES``) and the selections the matrix
runs — all on, nothing on, each switch alone on, each alone off, and all-pairs rows over the
switches (``allpairs``). Governance and redaction are no switch: they are always on.

A built-in switch (``Switch.built_in``: the schedule tools, ``ask_user``, the harness's shell,
memory's recall) is on as the harness comes: a selection that turns nothing off keeps it
(``none``, each ``only``), its ``without`` row, the all-pairs rows and ``bare`` (nothing at
all) turn it off."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from tests.matrix.allpairs import allpairs
from tests.matrix.model import Selection, Switch

SWITCHES: Final[tuple[Switch, ...]] = (
    Switch(
        "memory",
        "memory (push, pull, records)",
        "MEMORY_URL, or Harness(memory=client); off: memory=False",
    ),
    Switch(
        "gateway",
        "the Bifrost gateway (MCP tools, stored prompts)",
        "LLM_GATEWAY=bifrost, or Harness(gateway=); off: gateway=False",
    ),
    Switch("judges", "online judges", "h.wrap(judges=[...]) (llm_judge(sample=))"),
    Switch(
        "grounding",
        "grounding checks",
        "a fixed share of runs with memory; off: without='grounding'",
        requires=frozenset({"memory"}),
        without="grounding",
    ),
    Switch("tracing", "tracing (OTel spans)", "OTEL_EXPORTER_OTLP_ENDPOINT, or the app's provider"),
    Switch("agent_timeout", "the agent's time limit", "h.wrap(..., run_timeout=)"),
    Switch(
        "version",
        "the agent's version",
        "h.wrap(..., version=) or OTEL_RESOURCE_ATTRIBUTES=service.version=",
    ),
    Switch("hooks", "hooks around runs and tool calls", "h.wrap(hooks=[...])"),
    # parts of a service, each off with without= while the service is on
    *(
        Switch(
            name, title, f"on with {'+'.join(needs)}; off: without={name!r}", frozenset(needs), name
        )
        for name, title, needs in (
            # the tool hints come with the pushed context; Code Mode is scripts over the MCP
            # tools
            ("tool_search", "tool search (the hints and memory's tool_search)", ("memory",)),
            ("mcp", "the key's MCP tools (and Code Mode)", ("gateway",)),
            ("code_mode", "Code Mode", ("gateway", "mcp")),
        )
    ),
    # built in: on as the harness comes (recall wherever memory is), off with without=
    *(
        Switch(
            name,
            title,
            f"built in{' with ' + '+'.join(needs) if needs else ''}; off: without={name!r}",
            frozenset(needs),
            name,
            built_in=True,
        )
        for name, title, needs in (
            ("runs", "the agent's run-store tools: the schedule tools and list_runs", ()),
            ("ask", "ask_user, given by itself to a chat front end's run", ()),
            ("code", "the shell the harness gives an agent by itself", ()),
            ("recall", "memory's recall for the request, in its context", ("memory",)),
        )
    ),
)
BY_ID: Final = {s.id: s for s in SWITCHES}
ALL: Final = frozenset(BY_ID)


# --------------------------------------------------------------------------- selections
def closure(on: frozenset[str]) -> frozenset[str]:
    """``on`` with what each switch in it requires, and what those require."""
    found = set(on)
    while True:
        more = {r for name in found for r in BY_ID[name].requires} - found
        if not more:
            return frozenset(found)
        found |= more


def as_it_comes(on: frozenset[str]) -> frozenset[str]:
    """``on`` with the built-in switches whose requirements it holds: what a user who turned
    on ``on`` and nothing off has."""
    return on | {s.id for s in SWITCHES if s.built_in and s.requires <= on}


def valid(row: Mapping[str, object]) -> bool:
    """A (partial) row of switch values breaks no ``requires``."""
    for name, value in row.items():
        if value:
            for needed in BY_ID[name].requires:
                if row.get(needed) is False:
                    return False
    return True


def selections() -> list[Selection]:
    """All on, nothing on (the built-ins as they come), nothing at all, each switch alone on
    (one that is not ``none`` or an earlier one's) and alone off, then the all-pairs rows that
    are not one of those."""
    found: list[Selection] = [
        Selection("all", ALL, kind="all"),
        Selection("none", as_it_comes(frozenset()), kind="none"),
        Selection("bare", frozenset(), kind="bare"),
    ]
    for switch in SWITCHES:
        alone = as_it_comes(closure(frozenset({switch.id})))
        if all(s.on != alone for s in found):
            found.append(Selection(f"only.{switch.id}", alone, kind="only"))
    for switch in SWITCHES:
        off = {switch.id} | {s.id for s in SWITCHES if switch.id in s.requires}
        found.append(Selection(f"without.{switch.id}", ALL - off, kind="without"))
    seen = {s.on for s in found}
    rows = allpairs({s.id: (True, False) for s in SWITCHES}, valid)
    for n, row in enumerate(rows):
        on = frozenset(name for name, value in row.items() if value)
        if on not in seen:
            seen.add(on)
            found.append(Selection(f"pairs.{n}", on, kind="pairs"))
    return found


def pair_rows() -> list[frozenset[str]]:
    """The all-pairs rows over the switches (what the ``pairs.*`` selections come from)."""
    rows = allpairs({s.id: (True, False) for s in SWITCHES}, valid)
    return [frozenset(name for name, value in row.items() if value) for row in rows]


SELECTIONS: Final = selections()
SELECTION_BY_ID: Final = {s.id: s for s in SELECTIONS}
