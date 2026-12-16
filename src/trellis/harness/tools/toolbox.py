"""An agent's toolbox: the tools its builder declares (``ReAct(tools=, subagents=)``:
functions, sub-agents, ``a2a``, ``openapi``, the MCP servers it reaches itself — ``tools.mcp``)
and every MCP tool its Bifrost virtual key allows, published to the tool catalog, with Code
Mode where it is safe.

1. **list** — the local sources, and the gateway's MCP listing for the virtual key; an MCP
   server reached both directly and through the gateway is an error (one path per server)
   (kept ``Settings.tools_ttl``, :data:`TOOLS_TTL_SECONDS` by default; while a listing fails
   the last one stands, listed again after ``tools_retry``, :data:`TOOLS_RETRY_SECONDS`;
   listed again at once when a source says its tools changed — MCP's
   ``notifications/tools/list_changed`` — or a call's error suggests they did: ``fresh.
   Changed``); an MCP tool's side effects come
   from its server's annotations (:func:`side_effects_of`, idempotent when it says so), a local
   tool's from its declaration; a tool the gateway would run itself (its client's
   ``tools_to_auto_execute``: a call of it never reaches the harness) is left out, with a
   warning;
2. **lint** — what makes the tools hard for a model to choose among (``tools.lint``: a
   missing or short description, an undescribed parameter, a name a model API refuses, two
   tools described alike, too many at once), logged as warnings when the names listed change;
3. **publish** — every tool goes to the catalog (MCP tools with their annotations, local tools
   with their declared side effects) through governance, in the background, once per content;
   a tenant's first hints wait, at most :data:`INDEX_WAIT_SECONDS`, until tool search finds
   them (:meth:`Toolbox.indexed`): asked before, every hint is a zero;
4. **Code Mode** — the Code Mode servers whose tools all only read (as governance says now:
   the catalog's risk over the tools' own, and no approval rule), when there are at least
   :data:`CODE_MODE_MIN_SERVERS` of them or :data:`CODE_MODE_MIN_TOOLS` tools between them,
   are offered as Bifrost's Code Mode meta-tools (one script instead of many calls); every
   other tool stays a normal tool, so no script ever reaches a tool that writes;
5. **chains** — a tool whose output another takes as an argument, as their schemas say
   (``tools.links``), says so in its description (``Chains: find_sku → sku_id →
   get_stock.``).

Whether a call runs, is announced or asks is not the toolbox's: governance decides it at each
call (``trellis.harness.governance``, asked by the bridge).
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import ConfigurationError, ToolSpec
from trellis.harness.clients.bifrost import Gateway, code_mode_tools
from trellis.harness.fresh import Changed, Fresh
from trellis.harness.governance import Governance
from trellis.harness.governance.catalog import RISKS, Rule
from trellis.harness.runtime import current
from trellis.harness.tools.base import REMOTE_TIMEOUT_SECONDS, Source, Tool, data_of
from trellis.harness.tools.links import chained, links
from trellis.harness.tools.lint import lint
from trellis.harness.tools.mcp import MCPSource, side_effects_of
from trellis.harness.tools.sources import OpenAPISource

if TYPE_CHECKING:
    from bifrost_sdk import ToolDef

log = logging.getLogger("trellis.tools")
#: The findings of the tool check the toolbox says one by one, besides the set's: the rest
#: are counted (:data:`LINT_MORE`).
LINT_SAID: Final = 20
#: How many earlier tools the toolbox's check finds each tool alike at most, the first in order.
LINT_PARTNERS: Final = 8
#: The findings past :data:`LINT_SAID`, counted by kind: how many, and of each kind.
LINT_MORE: Final = (
    "tool choice: and %d more (%s): trellis.harness.tools.lint.lint(specs) lists every one"
)

#: What the toolbox says once of the tools that declare no side effects, when it lists them.
UNDECLARED_SAID: Final = (
    "these tools do not say what they do, so each of their calls waits for a person's "
    'approval: %s — say it where the tool is defined (@tool(side_effects="read"), "write" or '
    '"irreversible"; a LangChain tool: metadata={"side_effects": "read"}), or give it its '
    "risk in the tool catalog"
)
#: Code Mode is chosen for the read-only Code Mode servers from this many servers, or tools.
CODE_MODE_MIN_SERVERS: Final = 3
CODE_MODE_MIN_TOOLS: Final = 20
#: How long the tools' definitions (the local sources, the gateway's MCP listing) are kept
#: before they are listed again; while listing them fails (the gateway is down), the last
#: definitions stand and are listed again after :data:`TOOLS_RETRY_SECONDS`. The defaults of
#: ``Settings.tools_ttl`` and ``tools_retry`` (``TRELLIS_TOOLS_TTL``, ``TRELLIS_TOOLS_RETRY``).
TOOLS_TTL_SECONDS: Final = 300.0
TOOLS_RETRY_SECONDS: Final = 30.0
#: How long a toolbox's first hints wait for tool search to find the tools it published, and
#: how often it looks.
INDEX_WAIT_SECONDS: Final = 5.0
INDEX_POLL_SECONDS: Final = 0.25


class NameClash(ConfigurationError):
    """Two of an agent's sources list a tool of one name. At the first listing it is a
    configuration error (the agent does not start); a clash a later listing finds keeps the
    last listing, said once (:class:`Toolbox`)."""


@dataclass(frozen=True, slots=True)
class Listing:
    """What the toolbox holds: the local tools and the MCP definitions the key allows."""

    local: list[Tool]
    defs: list[ToolDef]
    #: the annotations of the tools of the MCP servers reached directly, by tool name
    hints: dict[str, dict[str, Any]] | None = None

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.local] + [d.name for d in self.defs]


async def listed(sources: Sequence[Source], *, gateway: Gateway | None) -> Listing:
    """The tools' definitions: the local sources and the MCP tools the virtual key allows,
    less those the gateway would run itself."""
    local: list[Tool] = []
    hints: dict[str, dict[str, Any]] = {}
    servers: Counter[str] = Counter()
    #: the sources that list each name
    whose: defaultdict[str, list[str]] = defaultdict(list)
    for source in sources:
        resolved = await source.resolve()
        local.extend(resolved)
        for tool in resolved:
            whose[tool.name].append(_named(source))
        if isinstance(source, MCPSource):
            hints.update(source.annotations)
            servers[source.server or ""] += 1
    defs: list[ToolDef] = []
    if gateway is not None:
        defs = await gateway.tools()
        defs = await _not_auto_executed(gateway, defs) if defs else defs
    listing = Listing(local, defs, hints)
    both = sorted({d.client for d in defs} & set(servers))
    if both:
        raise ConfigurationError(
            f"the MCP server {', '.join(both)} is reached both through the gateway and by "
            "mcp(...): keep one path (name= renames a server of your own)"
        )
    twice = sorted(name for name, n in servers.items() if n > 1)
    if twice:
        raise ConfigurationError(
            f"two mcp(...) entries are the server {', '.join(twice)}: give one a name="
        )
    for d in defs:
        whose[d.name].append("the gateway")
    twice = sorted(name for name, n in Counter(listing.names).items() if n > 1)
    if twice:
        said = "; ".join(f"{name} ({' and '.join(whose[name])})" for name in twice)
        raise NameClash(f"two tools are named {said}")
    return listing


def _named(source: Source) -> str:
    """A source as a clash names it: never a URL's credentials or a command's environment."""
    if isinstance(source, MCPSource):
        return f"mcp({source.server})"
    if isinstance(source, OpenAPISource):
        return f"openapi({source.named})"
    return type(source).__name__


async def _not_auto_executed(gateway: Gateway, defs: list[ToolDef]) -> list[ToolDef]:
    """``defs`` less the tools in their client's ``tools_to_auto_execute`` (Agent Mode): the
    gateway answers the model's call of one itself, inside the completion, so it would never
    reach the harness's governance, journal or records. Not checked (and every tool kept, the
    gateway refusing such a call under the completions' deny-all scope) when the gateway's
    management API cannot be read."""
    try:
        auto = await gateway.auto_executed()
    except Exception as exc:
        log.info("the MCP clients' Agent Mode lists were not checked: %s", exc)
        return defs
    kept: list[ToolDef] = []
    for d in defs:
        names = auto.get(d.client, frozenset())
        if "*" in names or d.name.removeprefix(f"{d.client}-") in names:
            log.warning(
                "%s is not offered: its MCP client %s lists it in tools_to_auto_execute, so "
                "the gateway would run it itself, out of governance and the run's records; "
                "empty that list to use it",
                d.name,
                d.client,
            )
            continue
        kept.append(d)
    return kept


class Toolbox:
    """One agent's toolbox (``agent_id``'s) in one tenant, kept fresh: the definitions every
    ``Settings.tools_ttl`` seconds (the running harness's) and at once when a
    source says they changed (published through ``governance`` when they change; the last
    ones kept while listing fails, listed again after ``tools_retry``), the Code Mode choice as
    governance's rules stand. One refresh at a time: concurrent runs that find it stale share
    one listing."""

    def __init__(
        self,
        sources: Sequence[Source],
        *,
        gateway: Gateway | None,
        governance: Governance,
        agent_id: str | None = None,
    ) -> None:
        self._sources = list(sources)
        #: the sources' word of a change (``fresh.Changed``), as it stood at the last listing
        self._changes = [
            c for s in self._sources if isinstance(c := getattr(s, "changed", None), Changed)
        ]
        self._counted: list[int] | None = None
        #: whose toolbox it is: governance reads the rules learned for that agent
        self._agent_id = agent_id
        self._gateway = gateway
        self._governance = governance
        self._lock = asyncio.Lock()
        #: the clash a listing found that the last listing stands over, said once
        self._clash: str | None = None
        self._listings = Fresh(
            self._listed,
            what="the tools (the local sources and the gateway's MCP listing)",
            ttl=TOOLS_TTL_SECONDS,
            retry=TOOLS_RETRY_SECONDS,
            fatal=(ConfigurationError,),
        )
        #: the listing the tools were built from
        self._listing: Listing | None = None
        #: the tools as the rules last stood — with Code Mode and without — and those rules
        self._tools: dict[bool, list[Tool]] = {}
        self._rules: dict[str, Rule | None] | None = None
        #: the tools Code Mode reaches through its meta-tools, as the tools were last built
        self._hidden: dict[bool, list[str]] = {}
        #: whether the first hints waited for the index already
        self._index_waited = False

    async def tools(self, *, code_mode: bool = True) -> list[Tool]:
        """The tools: with Code Mode where it fits (``code_mode=False``: the Code Mode
        servers' tools as normal tools — ``without={"code_mode"}``)."""
        async with self._lock:
            self._timed()
            counted = [c.count for c in self._changes]
            if counted != self._counted:  # a source said its tools changed
                self._listings.expire()
                self._counted = counted
            listing = await self._listings.get()
            if listing is not self._listing:  # listed again
                if self._listing is None or listing.names != self._listing.names:
                    _linted(listing)
                self._listing, self._tools = listing, {}
                await _publish(self._governance, listing)
            rules = await self._governance.rules(listing.names, agent_id=self._agent_id)
            if rules != self._rules:
                self._tools, self._rules = {}, rules
            if code_mode not in self._tools:
                self._tools[code_mode] = self._built(listing, rules, code_mode=code_mode)
            return list(self._tools[code_mode])

    async def _listed(self) -> Listing:
        """The sources listed; where two of them now list one name (an app gained another's
        operation), the last listing stands, the clash said once: the runs go on."""
        try:
            return await listed(self._sources, gateway=self._gateway)
        except NameClash as exc:
            last = self._listings.value
            if last is None:
                raise
            if str(exc) != self._clash:
                self._clash = str(exc)
                log.warning("%s: the last listing stands until one is renamed", exc)
            return last

    def _timed(self) -> None:
        """How long the listing is kept: as the running harness's settings say
        (``Harness(config=)`` over the environment); outside a run (the tools published at the
        start), the defaults."""
        runtime = current()
        if runtime is None:
            self._listings.ttl, self._listings.retry = TOOLS_TTL_SECONDS, TOOLS_RETRY_SECONDS
            return
        settings = runtime.agent.harness.settings
        self._listings.ttl, self._listings.retry = settings.tools_ttl, settings.tools_retry

    def listed(self) -> list[str]:
        """The names of its sources' tools and the gateway's MCP tools (the virtual key's) as
        :meth:`tools` last listed them."""
        return self._listing.names if self._listing is not None else []

    def hidden(self, *, code_mode: bool = True) -> list[str]:
        """The tools behind Code Mode's meta-tools, as :meth:`tools` last built them: the hints
        may name them, and a run reaches them through the meta-tools."""
        return list(self._hidden.get(code_mode, ()))

    async def indexed(self, *, within: float = INDEX_WAIT_SECONDS) -> None:
        """Wait - the first time only, at most ``within`` seconds - until tool search finds the
        tools this toolbox published (``Governance.indexed``): hints asked before it are all
        zeros, and the tools they name are the toolbox's first in alphabetical order.
        A catalog that cannot be asked is not waited for."""
        if self._index_waited or self._listing is None:
            return
        self._index_waited = True
        names = _published(self._listing)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + within
        while True:
            try:
                if await self._governance.indexed(names):
                    return
            except Exception as exc:
                log.info("whether the tools are indexed could not be read: %s", exc)
                return
            if loop.time() >= deadline:
                log.info("the tools were not indexed in %.1f s: hints may miss them", within)
                return
            await asyncio.sleep(INDEX_POLL_SECONDS)

    def _built(
        self, listing: Listing, rules: dict[str, Rule | None], *, code_mode: bool
    ) -> list[Tool]:
        tools = list(listing.local)
        if self._gateway is not None:
            tools.extend(_mcp(self._gateway, listing, rules, code_mode=code_mode))
        offered = {t.name for t in tools}
        self._hidden[code_mode] = [d.name for d in listing.defs if d.name not in offered]
        return self._chained(tools, code_mode=code_mode)

    def _chained(self, tools: list[Tool], *, code_mode: bool) -> list[Tool]:
        """``tools``, each that feeds or is fed by another (``tools.links``: its output is
        another's argument, as their schemas say) saying so in its description. Code Mode's
        meta-tools are none of it."""
        chainable = [t.spec for t in tools if t.feature != "code_mode"]
        found = links(chainable)
        if not found:
            return tools
        described = {s.name: s for s in chained(chainable, found)}
        return [replace(t, spec=described.get(t.name, t.spec)) for t in tools]


def _mcp(
    gateway: Gateway, listing: Listing, rules: dict[str, Rule | None], *, code_mode: bool
) -> list[Tool]:
    tools = [
        Tool(
            _spec(
                d,
                side_effects=side_effects_of(d.annotations),
                idempotent=bool(d.annotations and d.annotations.idempotent_hint),
                **data_of(d.annotations, strict=False),
            ),
            functools.partial(gateway.execute, d.name, clients=(d.client,)),
            timeout=REMOTE_TIMEOUT_SECONDS,  # the gateway's server, as an mcp() one
            feature="mcp",
        )
        for d in listing.defs
    ]
    if not code_mode:
        return tools
    scriptable = _scriptable(listing.defs, {t.name: t for t in tools}, rules)
    if not scriptable:
        return tools
    return [
        *(t for t in tools if t.spec.server not in scriptable),
        *code_mode_tools(gateway, sorted(scriptable)),
    ]


def _scriptable(
    defs: list[ToolDef], tools: dict[str, Tool], rules: dict[str, Rule | None]
) -> set[str]:
    """The servers that go to Code Mode: Code Mode clients all of whose tools only read (the
    catalog's risk over their own, and no approval rule), when they are many enough."""

    def reads(tool: Tool) -> bool:
        rule = rules.get(tool.name)
        if rule is None:
            return tool.spec.side_effects == "read"
        return rule.risk == "read" and rule.approve_when is None

    by_server: dict[str, list[Tool]] = defaultdict(list)
    code_mode: dict[str, bool] = {}
    for d in defs:
        by_server[d.client].append(tools[d.name])
        code_mode[d.client] = code_mode.get(d.client, True) and d.code_mode
    servers = {
        server
        for server, found in by_server.items()
        if code_mode[server] and all(reads(t) for t in found)
    }
    count = sum(len(by_server[s]) for s in servers)
    large = len(servers) >= CODE_MODE_MIN_SERVERS or count >= CODE_MODE_MIN_TOOLS
    return servers if large else set()


def _linted(listing: Listing) -> None:
    """What makes the listed tools hard to choose among (``tools.lint``, each tool found alike
    at most :data:`LINT_PARTNERS` earlier ones): the set's findings and the first
    :data:`LINT_SAID` others, each a warning, then how many more of each kind (one warning for
    each finding of 2,000 operations described alike was 1,999,000 of them: 14 seconds of the
    run's first listing, the event loop held); and the tools that do not say what they do
    (:func:`said_undeclared`)."""
    specs = [t.spec for t in listing.local if t.spec.source != "memory"]
    found = lint([*specs, *(_spec(d) for d in listing.defs)], most=LINT_PARTNERS)
    tools = [f for f in found if f.tool is not None]
    for finding in [*tools[:LINT_SAID], *(f for f in found if f.tool is None)]:
        log.warning("tool choice: %s", finding)
    rest = Counter(f.code for f in tools[LINT_SAID:])
    if rest:
        kinds = ", ".join(f"{code} {count}" for code, count in rest.most_common())
        log.warning(LINT_MORE, rest.total(), kinds)
    said_undeclared(specs)


def said_undeclared(specs: Sequence[ToolSpec]) -> None:
    """One warning naming the tools of ``specs`` that declare no side effects: nothing stops
    them, and each of their calls waits for a person until they say what they do."""
    silent = sorted(s.name for s in specs if s.side_effects not in RISKS)
    if silent:
        log.warning(UNDECLARED_SAID, ", ".join(silent))


def _published(listing: Listing) -> list[str]:
    """The names :func:`_publish` sends: every tool but the memory service's own."""
    return [t.name for t in listing.local if t.spec.source != "memory"] + [
        d.name for d in listing.defs
    ]


async def _publish(governance: Governance, listing: Listing) -> None:
    """Every tool to the catalog: MCP tools with their annotations instead of side effects."""
    specs = [t.spec for t in listing.local if t.spec.source != "memory"]
    specs.extend(_spec(d) for d in listing.defs)
    hints = {
        d.name: d.annotations.model_dump(by_alias=True, exclude_none=True)
        for d in listing.defs
        if d.annotations
    }
    hints.update(listing.hints or {})
    await governance.publish(specs, annotations=hints)


def _spec(d: ToolDef, **fields: Any) -> ToolSpec:
    return ToolSpec(
        name=d.name,
        description=d.description,
        input_schema=d.parameters or {"type": "object"},
        source="mcp",
        server=d.client,
        **fields,
    )
