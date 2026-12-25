"""ACP agents: an agent the harness speaks to over the Agent Client Protocol
(https://agentclientprotocol.com), the open protocol editors drive coding agents with. The target
is an :class:`ACPAgent` — the command that starts the agent's ACP server, and how to run it —
and Kimi Code (:func:`kimi`) is the one ACP agent this release configures, pins and tests.

Why ACP for Kimi: Moonshot archived the Python Kimi CLI (``kimi-cli`` 1.52.0, its final
release, runs nothing) and the Python ``kimi-agent-sdk`` that wrapped it; its successor, Kimi
Code CLI (``@moonshot-ai/kimi-code``, TypeScript), is driven programmatically through ``kimi
acp`` — ACP over stdio, through the official Python SDK (``agent-client-protocol``).

* run: one ``kimi acp`` process per attempt (``bridges.acp_live.ACPSession``); ``initialize``, a
  session (``session/new``, or the session an earlier attempt kept resumed: ``session/resume``,
  else ``session/load``; forked, ``session/fork``, when another worker's process holds it),
  then ``session/prompt``. A conversation's turn that ends with work in the agent's background
  (Kimi's ``run_in_background``) leaves the process to the conversation, and the next turn is
  served by it (``bridges.acp_live``). Everything the agent does on its own — its built-in
  tools, its sub-agents and swarms, plan mode, goals, compaction — it does as it always does:
  the harness passes it through and maps what ACP shows of it, and reads its log for what ACP
  does not;
* tools: the harness's tools reach the agent as one more MCP server (``trellis``, so
  ``mcp__trellis__<tool>``), served for the process on the loopback interface
  (``tools.convert.mcp``), each call made in the run being served, and handed over in
  ``session/new``, beside the agent's own servers;
* permissions: the agent's own, then a person when it asks. It asks before the calls its own
  policy asks about (``session/request_permission``; one its rules allow, in its own
  configuration, it runs): a harness tool is let through (the bridge is its check); any other
  is decided as a harness call is — the run's hooks, governance by its risk
  (:data:`KIMI_BUILTINS`) and the tool catalog's rules — and then, as the agent asked, a
  person is asked (``bridge.asked``: a durable pause; once for a call governance asks about
  too), unless the call only reads (a read tool, or a shell command
  ``governance.shell.read_only`` reads as read-only). A rejection,
  and an edit, end the turn there and the agent is told in a prompt of its own (ACP's answer
  carries no reason and no arguments): why, or to call the tool again with the edited
  arguments — that call is approved when it comes. A request that offers a choice of the
  agent's own (Kimi's ``AskUserQuestion``, the plan its ``ExitPlanMode`` presents for review)
  is the agent's question to its user: the run's question (``Runtime.ask``), with every
  option it offers;
* records: every call the main agent runs itself is recorded as the run's once it ends
  (``tool_call`` / ``tool_call_update``: ``tools.bridge.observed``); a sub-agent's own calls are
  not shown over ACP — only those it asks permission for, which are governed. They are read
  from its own log (its ``tool.call``, ``tool.result``: ``acp_live.Calls``) and recorded the
  same way, once each: not one Kimi did not run (its approval refused), nor a harness tool's,
  which the bridge records as it makes it. A background sub-agent's are its child run's
  (``acp_live.Background.logged``, :meth:`_Records.ran`); a foreground sub-agent's, the turn's,
  as the work of the helper its ``Agent`` call started (its child run:
  ``acp_live.ACPSession._helping``, :meth:`Attempt.helped`);
* helpers: each sub-agent the agent starts or goes on with (Kimi's ``Agent``, its ``resume``)
  and each member of a swarm (``AgentSwarm``, its ``resume_agent_ids``) is a child run of the
  run (``bridges.helpers``), from the call to its result, of the call's whole arguments (its
  ``rawInput``, not the text so far a streaming model's updates show) — one run in the
  background, to its task's end (``acp_live.Background``), what Kimi then says of that end in
  a turn of its own told in a turn of the chat's own (:func:`_replied`);
  how many members a swarm runs at once is the harness's adaptive limit of child runs
  (``admission.py``), as ``KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY`` (the agent's own ``env``
  wins);
* pause: the turn is cancelled (``session/cancel``) and the process ends (kept while work in
  its background goes on); the session is in the journal and the next attempt resumes it,
  told to call the tool again, which the journal answers. The agent keeps its sessions on its
  machine (Kimi: ``KIMI_CODE_HOME``): a resume elsewhere says so and runs the prompt again in
  a new session, against the journal;
* spending: ACP's own ``usage`` on the prompt's answer when the agent gives it and the harness
  keeps no usage log of it; Kimi gives none, and its own usage log (``usage.record``, every
  model request of every agent, sub-agents included) is read as the turn runs — tokens only
  (dollars need the gateway's log: not yet); past the budget the turn is cancelled. A
  background sub-agent's is its run's from its spawn (``acp_live.ACPSession._spawned``);
* models: with a route that attributes calls (``Capability.ATTRIBUTION``: Bifrost) serving the
  harness and a ``model`` named, Kimi's model calls go through
  Bifrost's OpenAI route with the virtual key, carrying the deny-all MCP scope, the run's
  dimensions and its ``traceparent`` as ``KIMI_CODE_CUSTOM_HEADERS`` lines;
* stalls: a model step that sends nothing for ``runtime.STALL_SECONDS`` (the time a tool call
  runs not counted) ends the run with a ``ModelTimeout``;
* framework options: :class:`ACPAgent` fields — ``env`` and ``mcp_servers`` added to the
  agent's, ``cwd``, ``mode`` and ``model`` replacing them.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import functools
import html
import json
import logging
import os
import posixpath
import re
import shlex
import shutil
import tempfile
import time
import tomllib
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Final, cast

from trellis.contracts import (
    ConfigurationError,
    InterruptResolution,
    ToolCall,
    ToolError,
    ToolOutcome,
    ToolSpec,
    ToolStatus,
    stable_id,
)
from trellis.harness import admission, budget, children, compat, sandbox
from trellis.harness import skills as harness_skills
from trellis.harness.adapters.base import (
    Extracted,
    HistoryIn,
    Invocation,
    Keeps,
    Narrowing,
    Output,
    ToolFormat,
    builtin,
    helper,
    unique,
)
from trellis.harness.bounded import LRU, SAID_ONCE, LRUSet
from trellis.harness.bridges import live as shared
from trellis.harness.bridges import note
from trellis.harness.bridges.acp_live import (
    CANCEL_SECONDS,
    CODE,
    GONE,
    GONE_SAID,
    HARNESS_PREFIX,
    QUEUED,
    USAGE_SECONDS,
    WAITS,
    ACPRunError,
    ACPSession,
    Background,
    Ran,
    accounted,
    chosen,
    declined,
    dismissed,
    selected,
    shape,
    unfilled,
)
from trellis.harness.bridges.helpers import Kind, helping
from trellis.harness.bridges.live import LiveSessions, Turn
from trellis.harness.bridges.resumed import RESUMED, resumed_call
from trellis.harness.gateways import NO_KEY, Capability, OpenAICompatible
from trellis.harness.governance.shell import SHELLS, Shell
from trellis.harness.history import Called, Said, Speaker, marked
from trellis.harness.hooks import Hooks
from trellis.harness.journal import Pending, call_key
from trellis.harness.prompts import GatewayHeaders
from trellis.harness.runtime import Paused, Runtime
from trellis.harness.sandbox.base import (
    IDLE_DAYS,
    NoSuchFile,
    made_runnable,
    runnable,
    within_budget,
)
from trellis.harness.skills import given_set
from trellis.harness.tools import bridge, results
from trellis.harness.tools.ask import Field, ask_fields, ask_own
from trellis.harness.tools.base import UNDECLARED, SideEffects
from trellis.harness.tools.convert import SERVER, text_of
from trellis.harness.tools.elicit import Elicited, elicited
from trellis.harness.tools.query import KEPT_FOLDER, all_on_disk, kept_folder, saved, told_path

log = logging.getLogger("trellis.harness")

#: The key a turn's model steps are watched for a stall under (``Runtime.model_started``).
STEP: Final = "acp"
#: The model name an ACP agent's own usage is counted under when the target names none.
ACP_MODEL: Final = "acp"
#: How long, after a turn, the agent's usage log is read until it stops growing (at most), and
#: how often.
SETTLE_SECONDS: Final = 2.0
SETTLE_STEP: Final = 0.1
#: How long, once its session opened, an agent that connects to its MCP servers as a session
#: opens (``Profile.connects``) has to have listed the harness's tools (a connection alone is
#: not enough: one whose listing failed answers without them) and, where its log says so, taken
#: them (:data:`DISCOVERED`: a listing the server answered after the agent gave up on it is
#: one it does not have); and how many processes are started for a turn before one that never
#: does fails it.
CONNECT_SECONDS: Final = 10.0
CONNECT_TRIES: Final = 2
#: The most MCP tools the agent was seen calling that join its tool set (the most recent).
SEEN_KEPT: Final = 1024
#: The most terminals of a sandboxed run whose output is kept past their release.
TERMINALS_KEPT: Final = 16
#: The session modes the harness governs every call in: a mode that approves on its own
#: (Kimi's ``auto``, ``yolo``) never asks, and governance would never see the calls.
GOVERNED_MODES: Final = frozenset({"default", "plan"})
#: Kimi's log lines of a session's modes (``agents/main/wire.jsonl``): its permission mode
#: (:data:`KIMI_ASKS`: the one that asks before a call), and its plan mode going on and off.
PERMISSION_SET: Final = "permission.set_mode"
KIMI_ASKS: Final = "manual"
#: ... and the two session modes of Kimi's ACP server that ask (:data:`GOVERNED_MODES`): the
#: one that plans, and its default.
KIMI_PLANS: Final = "plan"
KIMI_DEFAULT: Final = "default"
PLAN_MODE: Final[Mapping[str, bool]] = {
    "plan_mode.enter": True,
    "plan_mode.cancel": False,
    "plan_mode.exit": False,
}
#: The framework options a run may give: :class:`ACPAgent` fields (``command`` and ``profile``
#: are the agent's own).
OPTIONS: Final = ("env", "cwd", "mcp_servers", "mode", "model")
#: The agent's answer to a turn it ended for a reason the run fails with.
FAILED_STOPS: Final = frozenset({"refusal", "max_turn_requests"})
#: The stop reason of a turn whose last reply reached the model's output limit (Kimi retries
#: such a reply itself first), and of one that ended as the agent ended it.
MAX_TOKENS: Final = "max_tokens"
END_TURN: Final = "end_turn"
#: How Kimi Code refuses a prompt at its launch, before its turn begins, when the session's
#: files were changed on disk by another process since this one loaded them: JSON-RPC's
#: ``invalid_request`` whose data's ``code`` is its ``session.stale`` (``mapPromptLaunchError``
#: in its ACP server). Nothing reached the model: the prompt is sent once more on the session
#: reopened (``ACPSession.reopened``).
INVALID_REQUEST: Final = -32600
SESSION_STALE: Final = "session.stale"
STALE_REOPENED: Final = (
    "the agent refused the prompt before its turn began: the session's files were changed by "
    "another process since this one loaded them; the session was reopened and the prompt sent "
    "again"
)
#: What the agent is told after a call the run rejected (ACP's answer carries no reason).
REJECTED: Final = "Your call to {tool} was not run: {why} Carry on with the task without it."
#: What the agent is told after a call whose arguments a reviewer (or a hook) changed (ACP's
#: answer carries no arguments): call it again with these, and that call runs.
EDITED: Final = (
    "A reviewer changed the arguments of your call to {tool}, so it was not run. Call {tool} "
    "again now with exactly these arguments: {args}"
)
#: The run event the agent's plan is (ACP's ``plan`` update: Kimi's todo list), its entries
#: as the agent tells them (``content``, ``status``, ``priority``).
PLAN: Final = "plan"
#: Why a run that answered for a turn of Kimi's own failed when its process ended first.
OWN_TURN_LOST: Final = "Kimi Code's session closed before the turn it ran by itself ended"
#: Why a run failed whose agent could not finish its turn: the agent's own error for it.
FAILED_TURN: Final = "the agent could not finish its turn: {why}"
#: What a person is asked when the agent offers options and says nothing with them.
CHOOSE: Final = "The agent asks you to choose."
#: What the agent is told when the person answered its question with words that are none of
#: the options it offered (``trellis.runs.answers.meant``): the question is dismissed and its
#: model reads their words, as a model reads an ``ask_user`` answer in words. Nothing is
#: guessed of them ("SUP-04", "not SUP-04", "the second one" are the model's to read).
ANSWERED: Final = 'The user answered your question "{question}" with: {answer}'
#: What an answer to the agent's question may be besides one of its options: words (with
#: several picks, a list of them or words), as ``ask_user``'s choice takes them.
IN_WORDS: Final[dict[bool, dict[str, Any]]] = {
    False: {"type": "string"},
    True: {"type": ["array", "string"], "items": {"type": "string"}, "minItems": 1},
}
#: Why the person denied the call, after the resumed session is told they did (ACP's answer
#: carries no reason: the prompt does).
DENIED_WHY: Final = "Their reason: {why}"
#: Why a sub-agent whose call failed without saying why ended.
SUBAGENT_FAILED: Final = "the sub-agent's call failed"
#: A swarm member in Kimi's ``AgentSwarm`` result, and each of its attributes (``agent_id``,
#: ``item`` — escaped as XML — ``outcome``; a resumed member's ``mode="resume"``; ``state``,
#: ``stop_reason``).
SWARM_MEMBER: Final = re.compile(r"<subagent(?P<attrs>[^>]*)>(?P<text>.*?)</subagent>", re.DOTALL)
SWARM_ATTR: Final = re.compile(r'(\w+)="([^"]*)"')
#: The sub-agent Kimi starts when an ``Agent`` call names none (and resumes none).
KIMI_SUBAGENT: Final = "coder"


# --------------------------------------------------------------------------- Kimi Code
#: Kimi Code's built-in tools, and what each does as governance sees it (the tool catalog's
#: word overrides it): reads run; writes, ``Bash`` among them, run and are announced, Kimi's
#: own policy asking first where it would (a team that wants every shell command approved
#: gives ``Bash`` the risk ``irreversible``, or an ``approve_when``, in the tool catalog); a
#: sub-agent's
#: call (``Agent``, ``AgentSwarm``) only hands work on — each of its calls Kimi asks about is
#: governed on its own. Any other tool Kimi asks about is a write.
KIMI_BUILTINS: Final[dict[str, SideEffects]] = {
    "Read": "read",
    "ReadMediaFile": "read",
    "Glob": "read",
    "Grep": "read",
    "FetchURL": "read",  # the catalog's alone: KIMI_NETWORK
    "WebSearch": "read",
    "TodoList": "read",
    "TaskList": "read",
    "TaskOutput": "read",
    "WaitFor": "read",
    "Skill": "read",
    "EnterPlanMode": "read",
    "ExitPlanMode": "read",
    "GetGoal": "read",
    "AskUserQuestion": "read",
    "Agent": "read",
    "AgentSwarm": "read",
    "Write": "write",
    "Edit": "write",
    "TaskStop": "write",
    "CreateGoal": "write",
    "UpdateGoal": "write",
    "SetGoalBudget": "write",
    "Bash": "write",
}
#: Kimi Code's built-in tools that reach the network outside the deployment: the tool catalog
#: decides them (``tools.bridge.outbound``: refused until an administrator gives them a risk
#: or an ``approve_when``), never a question to the run's user; they declare no risk of the
#: harness's (:func:`_risk`), so the catalog's is an administrator's. Kimi's own policy
#: runs them unasked: a run's Kimi is configured to ask about them (:data:`KIMI_ASKED`).
#: Refused for every call, they are not offered (``bridge.offline``: :func:`hidden_for`).
KIMI_NETWORK: Final = frozenset({"FetchURL", "WebSearch"})
#: What Kimi Code is called when a person is asked about a call it asks about.
KIMI_CODE: Final = "Kimi Code"
#: Kimi Code's built-in tools whose work needs Kimi to go on running after the turn: a scheduled
#: prompt (``CronCreate``) fires only in a session that is running then, and its list and delete
#: go with it. The harness runs ``kimi acp`` for one attempt and ends it, so a schedule would
#: never fire: Kimi's own switch turns scheduling off (:data:`KIMI_ENV`: a call answers "Cron
#: scheduling is disabled", and the model can say so), as Claude's are disallowed
#: (``claude.OUTLIVES_THE_QUERY``), and they are not of the run's tool set (no hint offers them).
#: Kimi still lists them: ACP has no way to take a built-in off (``kimi acp`` takes no agent file).
KIMI_OUTLIVES_THE_TURN: Final = ("CronCreate", "CronDelete", "CronList")
#: Why scheduling is off (:data:`KIMI_OUTLIVES_THE_TURN`).
CRON_OFF: Final = (
    "Kimi's scheduling is off: a scheduled prompt fires only while Kimi runs, and the harness "
    "ends Kimi once the run's work is done, so nothing would fire it"
)
#: Why Kimi's tower mode (``KIMI_CODE_EXPERIMENTAL_TOWER``: ``TowerInit``, ``TowerSpawn``,
#: ``TowerMerge``...) is off: ``TowerSpawn`` starts each worker in Kimi's ``auto`` permission
#: mode, which asks about none of its calls (:data:`GOVERNED_MODES`), so the harness would
#: govern none of them — a run's sub-agents work through ``Agent``, whose calls Kimi asks
#: about.
TOWER_OFF: Final = (
    "Kimi's tower mode is off: its workers run in Kimi's auto permission mode, which asks about "
    "none of their calls, so the harness could govern none of them (use Agent)"
)
#: What the harness sets in Kimi's environment, whatever the agent's own says, and why (said
#: on the run when the agent's own ``env`` asks otherwise): scheduling off (before, Kimi
#: scheduled a prompt nothing would fire, and answered as if it would: the break-and-fix gate),
#: and tower mode off (Kimi reads its environment's word over its config's).
#: Its own update and its usage reports are off too: a server's Kimi stays the version that
#: was tested, and sends its maker nothing of the tenants' use.
UPDATES_OFF: Final = (
    "Kimi does not update itself under the harness: an update would move it past the version "
    "the harness was tested with while it serves runs (install the version you want)"
)
TELEMETRY_OFF: Final = (
    "Kimi's usage reports to its maker are off under the harness: a server's runs are its "
    "tenants', and what is recorded of them is the harness's to keep"
)
KIMI_ENV: Final = {
    "KIMI_DISABLE_CRON": "1",
    "KIMI_CODE_EXPERIMENTAL_TOWER": "0",
    "KIMI_CODE_NO_AUTO_UPDATE": "1",
    "KIMI_DISABLE_TELEMETRY": "1",
}
KIMI_ENV_WHY: Final = {
    "KIMI_DISABLE_CRON": CRON_OFF,
    "KIMI_CODE_EXPERIMENTAL_TOWER": TOWER_OFF,
    "KIMI_CODE_NO_AUTO_UPDATE": UPDATES_OFF,
    "KIMI_DISABLE_TELEMETRY": TELEMETRY_OFF,
}
#: Where Kimi Code keeps its sessions, its config and its usage log, unless ``KIMI_CODE_HOME``
#: says.
KIMI_HOME: Final = "~/.kimi-code"
#: The environment Kimi Code reads its model from, and the headers it sends with each request.
KIMI_HEADERS: Final = "KIMI_CODE_CUSTOM_HEADERS"
#: The line of Kimi's usage log a model request's usage is on (``agents/<id>/wire.jsonl``).
USAGE_RECORD: Final = "usage.record"
#: The line every turn's end is on (Kimi 2.1's durable ``TurnEnded``: ``agentId``, ``turnId``,
#: ``reason`` completed, cancelled, failed or blocked), and the error code of a turn it ended
#: at its step limit (``loop_control.max_steps_per_turn``: reason failed) — over ACP a
#: finished turn with no answer. Its ``agent.turn.ended`` lines are another record.
TURN_ENDED: Final = "turn.ended"
AT_STEP_LIMIT: Final = "loop.max_steps_exceeded"
#: ... and its ``reason`` when Kimi could not finish the turn (its ``error`` says why).
TURN_FAILED: Final = "failed"
#: The line of a sub-agent's log that names the profile it was started with (its type).
PROFILE_BOUND: Final = "profile.bind"
#: The ``stopReason`` of a turn Kimi's own repeat breaker ended (``KIMI_CODE_REPEAT_BREAKER``:
#: the same call 12 times in a row, after reminders to answer): a finished turn with no answer.
REPEAT_BREAKER: Final = "repeat_breaker"
#: The line of the main agent's log Kimi writes when it compacts its history: the user's
#: messages kept word for word up to its limit (20,000 tokens: ``keptUserMessageCount``), past
#: it their start and end, the middle elided (``keptHeadUserMessageCount``: how many of the
#: start's). Its ``droppedCount`` is what its summary was not made of: they are kept either way.
COMPACTED: Final = "context.apply_compaction"
#: The line of the main agent's log Kimi writes as it takes an MCP server's tools into its tool
#: set (its ``serverName``: the server's), the tools its model is offered from then on: once for
#: each set of tools a session is given (a session resumed with the same tools holds the line
#: written before).
DISCOVERED: Final = "mcp.tools_discovered"
#: ... and the lines it writes when a clear or an undo drops the history's messages.
CLEARED: Final = frozenset({"context.clear", "context.undo", "context.undone"})
#: What a line of either holds, looked for before the line is read.
_DROPPING: Final = (b'"context.apply_compaction"', b'"context.clear"', b'"context.undo')


#: What an ACP agent the harness has no profile of is called when a person is asked about a
#: call it asks about.
THE_AGENT: Final = "The agent"


@dataclass(frozen=True, slots=True)
class Profile:
    """What the harness knows of an ACP agent it tested: its name (the ``compat.BINARIES``
    key), its built-in tools and their risk, the tools that start sub-agents (``helpers``) and
    swarms (``swarms``), its question tool (asked as the run's questions), how a run routes its
    model through the gateway (``routed``), where it logs its usage (``usage``), and what it
    is called when a person is asked about a call it asks about (``label``)."""

    name: str
    builtins: Mapping[str, SideEffects]
    helpers: frozenset[str] = frozenset()
    swarms: frozenset[str] = frozenset()
    questions: frozenset[str] = frozenset()
    routed: Callable[[dict[str, str], Runtime, str | None], None] | None = None
    usage: Callable[[Mapping[str, str], str], UsageLog] | None = None
    #: the programs it runs that must be on its ``PATH``, each with how to install it: checked
    #: before it starts (:func:`missing`), so it neither fails at its first use nor downloads one
    needs: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: the variable that names where the agent keeps its state (sessions, config, skills), set
    #: to a home of the run's own when the run gives it one (a sandboxed run)
    home: str | None = None
    #: the variable that caps how many members of a swarm the agent runs at once: set to the
    #: harness's adaptive limit of child runs (``admission.py``) unless the agent's own ``env``
    #: names it
    swarm_limit: str | None = None
    #: what is set in the agent's environment whatever its own says: what a run of it cannot
    #: keep or govern, turned off (Kimi's scheduling, its tower mode) — and why each is, said
    #: on the run when the agent's own ``env`` asks otherwise (``env_why``)
    env: Mapping[str, str] = field(default_factory=dict)
    env_why: Mapping[str, str] = field(default_factory=dict)
    #: the rules of the agent's own configuration that let it run a call without asking, for
    #: an environment and a working folder: a run of an agent that holds any is not started
    #: (:data:`UNASKED`)
    allows: Callable[[Mapping[str, str], str], list[str]] | None = None
    #: the agent's home of a tenant's user (its ``home`` variable's value), for an
    #: environment, a working folder and whose it is: every run that is not sandboxed gets its
    #: user's own, never one shared with another user's (sessions, caches); the last, its own
    #: tools the run's configuration takes off its model's list (:func:`hidden_for`)
    homed: (
        Callable[[Mapping[str, str], str, tuple[str, str], Sequence[str], Sequence[str]], str]
        | None
    ) = None
    #: whether the team's own configuration, for an environment, leaves one of the agent's own
    #: tools on its model's list (``None``: it has no say in it)
    lists: Callable[[Mapping[str, str], str], bool] | None = None
    label: str = THE_AGENT
    #: it connects to the MCP servers a session is given while it opens the session (Kimi Code
    #: waits for them before its first model request): one that did not list the harness's tools
    #: would answer without the run's tools, so it is started again (:data:`CONNECT_TRIES`)
    connects: bool = False
    #: the longest tool result it hands its model whole, where that is shorter than the
    #: harness's (``tools.results.MAX_CHARS``): past it the agent keeps the result itself, in
    #: a folder of its own the run's journal does not hold and ``query_result`` does not
    #: reach, so the harness keeps one that long first (``convert.mcp.Tools.most``)
    results: int | None = None
    #: the most characters of a skill's description it lists, where it lists a skill's
    #: ``when_to_use`` whole: a longer description is written with its rest there
    #: (``skills.Chosen.skill_md``), so its model reads all of it
    described: int | None = None


def _kimi_routed(env: dict[str, str], runtime: Runtime, model: str | None) -> None:
    """Kimi's model calls through Bifrost when it serves the harness (a route with
    ``Capability.ATTRIBUTION``) and the agent names its
    model (its own ``KIMI_MODEL_BASE_URL`` wins): Bifrost's OpenAI route, the virtual key, and —
    on Bifrost's route — its headers as ``KIMI_CODE_CUSTOM_HEADERS`` lines beside the agent's
    own: the deny-all MCP scope, the run's dimensions and its ``traceparent``. Elsewhere Kimi
    calls the model it is configured with (said once)."""
    gateway = runtime.agent.harness.model_gateway
    bifrost = cast("OpenAICompatible", gateway) if gateway.has(Capability.ATTRIBUTION) else None
    if bifrost is not None and model and "KIMI_MODEL_BASE_URL" not in env:
        env["KIMI_MODEL_PROVIDER_TYPE"] = "openai"
        env["KIMI_MODEL_BASE_URL"] = bifrost.url
        env["KIMI_MODEL_API_KEY"] = bifrost.key or NO_KEY
        env["KIMI_MODEL_NAME"] = bifrost.routed(model)
    elif model:
        env.setdefault("KIMI_MODEL_NAME", model)
    if bifrost is None or not env.get("KIMI_MODEL_BASE_URL", "").startswith(bifrost.origin):
        _unrouted(runtime.agent_id)
        return
    ours = GatewayHeaders().now()
    lines = (env.get(KIMI_HEADERS) or "").splitlines()
    kept = [line for line in lines if line.partition(":")[0].strip().lower() not in ours]
    env[KIMI_HEADERS] = "\n".join([*kept, *(f"{k}: {v}" for k, v in ours.items())])


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent, of the most recent
def _unrouted(agent_id: str) -> None:
    log.info(
        "Kimi's model calls do not go through Bifrost (no LLM_GATEWAY=bifrost, no model= named, or "
        "the agent's own KIMI_MODEL_BASE_URL): the gateway does not attribute them to the "
        "run; their tokens are counted from Kimi's usage log",
        extra={"agent_id": agent_id},
    )


class UsageLog:
    """Kimi's usage log of one session: each model request's usage, every agent's — the main
    agent's and each sub-agent's own file (``<home>/sessions/<workspace>/<session>/agents/
    <agent>/wire.jsonl``, a ``usage.record`` line each) — read from where the attempt began
    (:meth:`start`: what an earlier attempt read is in the journal's spending)."""

    def __init__(self, home: Path, session_id: str) -> None:
        self.home = home
        self.session_id = session_id
        #: how far each file was read, in bytes
        self.read_to: dict[Path, int] = {}
        #: the main agent's step limit, when its turn ended there (:data:`AT_STEP_LIMIT`)
        self.limited: int | None = None
        #: whether the main agent's turn ended in the log (:data:`TURN_ENDED`): it is logged
        #: a moment after the turn's last usage, the step limit's reason in it
        self.ended = False
        #: whether Kimi's repeat breaker ended the main agent's latest turn (:data:`REPEAT_BREAKER`)
        self.broken = False
        #: the error Kimi could not finish the main agent's latest turn for (its provider's,
        #: past Kimi's own retries), when it ended ``failed`` anywhere but at its step limit
        self.failed: dict[str, Any] | None = None
        #: the main agent's compactions read since the run last said them (:data:`COMPACTED`)
        self.compactions: list[dict[str, Any]] = []
        #: the agents whose log is not read (a background sub-agent's: its run's to count)
        self.skip: set[str] = set()

    def _files(self, agent: str = "*") -> list[Path]:
        found = self.home.glob(f"sessions/*/{self.session_id}/agents/{agent}/wire.jsonl")
        return sorted(path for path in found if path.parent.name not in self.skip)

    def holds(self, path: str) -> bool:
        """Whether ``path`` (absolute; its ``..`` and links followed) is in the session's own
        folder (``sessions/<workspace>/<session>``): where Kimi keeps its own tools' long
        outputs (a ``Bash`` call's ``agents/<agent>/tasks/<id>/output.log``, another tool's
        ``tool-results``) and names the file, for its model to page with ``Read`` or search
        with ``Grep`` — the run's own work, as its folders are."""
        if not os.path.isabs(path):
            return False
        sessions = Path(os.path.realpath(self.home / "sessions"))
        try:
            inside = Path(os.path.realpath(path)).relative_to(sessions)
        except ValueError:
            return False
        return len(inside.parts) >= 2 and inside.parts[1] == self.session_id

    def took(self, server: str) -> bool:
        """Whether the main agent's log says Kimi took ``server``'s tools (:data:`DISCOVERED`)."""
        return any(
            entry.get("type") == DISCOVERED and entry.get("serverName") == server
            for path in self._files("main")
            for entry in map(_json_line, path.read_bytes().splitlines())
        )

    def removed(self) -> None:
        """The session's own files removed from Kimi's home: its folder
        (``sessions/<workspace>/<session>``), its log in it. What Kimi keeps for every session
        — its login, its config, its skills — stays. Only a folder of that name directly in a
        workspace's is removed, whatever the agent named its session."""
        for workspace in self.home.glob("sessions/*"):
            folder = workspace / self.session_id
            if folder.resolve().parent == workspace.resolve() and folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)

    def profile(self, agent: str) -> str | None:
        """The profile Kimi started the sub-agent ``agent`` (its id) with: its type, which a
        resumed agent keeps (its log's ``profile.bind``); ``None`` when no log of it says."""
        for path in self._files(agent):
            for line in path.read_bytes().splitlines():
                entry = _json_line(line)
                if entry.get("type") == PROFILE_BOUND:
                    return str(entry.get("profileName") or "") or None
        return None

    def mode(self) -> tuple[str, str | None]:
        """The session mode Kimi's log says the main agent is in, as its ACP server names it
        (``plan`` while its plan mode is on, else ``default``), and the permission mode it
        approves on its own in there (``auto``, ``yolo``: it asks about nothing) — ``None``
        when it asks before a call (``manual``). Kimi's ``config.toml`` starts a session in
        either (``default_plan_mode``, ``default_permission_mode``) and its ACP server still
        answers ``default``: the log is what says. Read whole, once a session is opened."""
        planning, permission = False, KIMI_ASKS
        for path in self._files("main"):
            with path.open("rb") as file:
                for line in file:
                    entry = _json_line(line)
                    kind = entry.get("type")
                    if kind == PERMISSION_SET:
                        permission = str(entry.get("mode"))
                    elif kind in PLAN_MODE:
                        planning = PLAN_MODE[kind]
        return ("plan" if planning else "default"), (
            None if permission == KIMI_ASKS else permission
        )

    def dropped(self) -> int:
        """How many times Kimi dropped what the main agent's history held of the user's
        messages — the note given with them among them (``bridges.note``): a compaction that
        did not keep them whole (:data:`COMPACTED`; a line it does not say so of counted), a
        clear, an undo (:data:`CLEARED`). Read whole, each time it is asked."""
        count = 0
        for path in self._files("main"):
            with path.open("rb") as file:
                for line in file:
                    if not any(mark in line for mark in _DROPPING):
                        continue
                    entry = _json_line(line)
                    kind = entry.get("type")
                    if kind in CLEARED or (kind == COMPACTED and not _kept_whole(entry)):
                        count += 1
        return count

    def asking_in(self, mode: str | None) -> tuple[str, tuple[str, ...]]:
        """The mode the session is to ask in — ``mode``, else the one it is in — and the
        modes to set, in order, to get it there. Kimi's ACP server refuses to enter the plan
        mode of a session already in it, leaving its permission mode as it was: so a session
        that plans and asks is set nothing (its plan as it is), and one that plans but
        approves on its own leaves plan mode first — only Kimi's ``config.toml`` starts a
        session so, its plan not begun."""
        at, alone = self.mode()
        wanted = mode or at
        if at == wanted == KIMI_PLANS:
            return wanted, (() if alone is None else (KIMI_DEFAULT, KIMI_PLANS))
        return wanted, (wanted,)

    def start(self) -> None:
        for path in self._files():
            self.read_to[path] = path.stat().st_size

    def entries(self) -> list[tuple[str, dict[str, Any]]]:
        """The lines written since the last read, each with the agent whose log it is in (a
        line still being written is left for the next). Kimi writes a sub-agent's lines in its
        own log before its end in the main agent's, and may write both between the reads of
        two files: the main agent's log is read first and its lines given last, so an end is
        never read before a line its sub-agent wrote ahead of it."""
        files = self._files()
        main = [path for path in files if path.parent.name == "main"]
        others = [path for path in files if path not in main]
        lines = {path: self._unread(path) for path in [*main, *others]}
        return [line for path in [*others, *main] for line in lines[path]]

    def _unread(self, path: Path) -> list[tuple[str, dict[str, Any]]]:
        at = self.read_to.get(path, 0)
        with path.open("rb") as file:
            file.seek(at)
            data = file.read()
        end = data.rfind(b"\n") + 1
        self.read_to[path] = at + end
        return [(path.parent.name, _json_line(line)) for line in data[:end].splitlines()]

    def records(self) -> list[dict[str, Any]]:
        """The usage records written since the last read (and the main agent's turn's end and
        its compactions)."""
        found: list[dict[str, Any]] = []
        for agent, entry in self.entries():
            if entry.get("type") == USAGE_RECORD and isinstance(entry.get("usage"), dict):
                found.append(entry)
            elif entry.get("type") == COMPACTED and agent == "main":
                self.compactions.append(entry)
            elif entry.get("type") == TURN_ENDED and entry.get("agentId") == "main":
                self.ended = True
                self.broken = entry.get("stopReason") == REPEAT_BREAKER
                error = entry.get("error") or {}
                if error.get("code") == AT_STEP_LIMIT:
                    self.limited = int((error.get("details") or {}).get("maxSteps") or 0)
                elif entry.get("reason") == TURN_FAILED:
                    self.failed = error
        return found


def _answers(item: Any, answered: bool) -> bool:
    """Whether the turn has an answer after ``item``: text after its last tool call, as
    :meth:`ACPAdapter.extract` reads it."""
    from acp.schema import AgentMessageChunk, TextContentBlock, ToolCallStart

    if isinstance(item, ToolCallStart):
        return False
    if isinstance(item, AgentMessageChunk) and isinstance(item.content, TextContentBlock):
        return answered or bool(item.content.text)
    return answered


def _under_way(item: Any) -> bool:
    """Whether ``item`` is an update of a call neither ended nor given its arguments whole,
    which nothing reads once it is seen (:meth:`Attempt._seen`): never the turn's to keep. As a
    model streams a call's arguments, Kimi sends each piece with all those before it: kept to
    the turn's end, the updates of one command of 200,000 characters took 6.5 GB."""
    from acp.schema import ToolCallProgress

    ended = getattr(item, "status", None) in ("completed", "failed")
    return isinstance(item, ToolCallProgress) and item.raw_input is None and not ended


def _kept_whole(compacted: dict[str, Any]) -> bool:
    """Whether Kimi's compaction (:data:`COMPACTED`) kept the user's messages word for word:
    some kept, none elided."""
    kept = compacted.get("keptUserMessageCount")
    elided = compacted.get("keptHeadUserMessageCount") is not None
    return isinstance(kept, int) and kept > 0 and not elided


def _json_line(line: bytes) -> dict[str, Any]:
    try:
        entry = json.loads(line)
    except ValueError:
        return {}
    return entry if isinstance(entry, dict) else {}


def _kimi_usage(env: Mapping[str, str], session_id: str) -> UsageLog:
    home = env.get("KIMI_CODE_HOME") or KIMI_HOME
    return UsageLog(Path(home).expanduser(), session_id)


def _kimi_rules(env: Mapping[str, str], cwd: str) -> dict[str, list[str]]:
    """The permission rules of Kimi's own configuration, by decision (``allow``, ``ask``,
    ``deny``), each by its pattern: those of its ``config.toml`` (``[permission]``: a ``rules``
    entry with its decision; an ``allow``, ``ask`` or ``deny`` entry — a pattern, or a tool with
    what it matches) and of a project's ``.kimi-code/local.toml``, in ``cwd`` or a folder above
    it (Kimi reads its project's: every one above is looked at, which misses none). A file
    that is not TOML holds none: Kimi itself refuses to start on it."""
    home = Path(env.get("KIMI_CODE_HOME") or KIMI_HOME).expanduser()
    above = [Path(cwd), *Path(cwd).parents]
    found: dict[str, list[str]] = {"allow": [], "ask": [], "deny": []}
    for path in (home / "config.toml", *(folder / ".kimi-code" / "local.toml" for folder in above)):
        try:
            permission = tomllib.loads(path.read_text(encoding="utf-8")).get("permission")
        except (OSError, tomllib.TOMLDecodeError):
            continue
        section = permission if isinstance(permission, dict) else {}
        rules = [(r.get("decision"), r) for r in section.get("rules") or ()]
        rules += [(decision, r) for decision in found for r in section.get(decision) or ()]
        for decision, rule in rules:
            tool, matches = rule.get("tool"), rule.get("match") or rule.get("pattern")
            pattern = f"{tool}({matches})" if tool and matches else str(tool or matches)
            found.setdefault(str(decision), []).append(pattern)
    return found


def kimi_allows(env: Mapping[str, str], cwd: str) -> list[str]:
    """The rules of Kimi's own configuration that let it run a call without asking, by their
    pattern: its ``allow`` rules (:func:`_kimi_rules`; since Kimi Code 2.6 they apply over
    ACP) that no ``ask`` rule of the same pattern stands before — Kimi's policy reads its
    ``ask`` rules first, so such a call is asked about."""
    rules = _kimi_rules(env, cwd)
    return [pattern for pattern in rules["allow"] if pattern not in rules["ask"]]


#: What of the team's Kimi home a user's own links to: its login, and what it set Kimi up
#: with. Its sessions, its logs and what Kimi caches are the user's own.
KIMI_SHARED: Final = ("credentials", "skills", "agents", "plugins", "AGENTS.md", "mcp.json")
#: Kimi's own tools its default policy runs unasked (its ``default-tool-approve``; and, from
#: Kimi Code 2.8, a ``Bash`` command it reads as read-only, ``ls`` or ``git log``: its
#: ``bash-read-only-approve``) that a run's Kimi asks about all the same, so governance decides
#: each call (a read, unless the catalog says more): a skill loaded (``Skill``) is a call of
#: the run, as Claude's is, and every ``Bash`` call is decided alike. An ``ask`` rule of Kimi's
#: config comes before that policy (its ``user-configured-ask``).
KIMI_ASKED: Final = (
    "Skill",
    *sorted(KIMI_NETWORK),
    "Glob",
    "Grep",
    "ReadMediaFile",
    "Bash",
)
#: Kimi Code's tools that read files on this machine in its own process, as the service's user
#: (a sandboxed run's ``Read`` of UTF-8 text goes to its sandbox over ACP, any other to this
#: machine: ``Sandboxed``), and the argument naming the folder or file: one outside the folders
#: the run may read is refused (:data:`OUTSIDE`). A relative path out of its folder, or a
#: ``Glob`` pattern's, Kimi refuses itself.
KIMI_FILE_PATHS: Final = {"Glob": "path", "Grep": "path", "ReadMediaFile": "path"}
#: Why such a call was not run.
OUTSIDE: Final = (
    "{path} is outside the folders this run works in, and {tool} reads it as this service: "
    "its files are not the run's."
)
#: The forms an ``ask`` rule of Kimi's config takes after the team's config (``pattern``: its
#: pattern, as TOML): a ``[[permission.rules]]`` entry, else — the team's ``rules`` written
#: inline, which no table extends — a ``[[permission.ask]]`` one; Kimi reads both.
KIMI_ASK_FORMS: Final = (
    '\n[[permission.rules]]\ndecision = "ask"\npattern = {pattern}\n',
    "\n[[permission.ask]]\npattern = {pattern}\n",
)


def kimi_home(
    env: Mapping[str, str],
    cwd: str,
    owner: tuple[str, str],
    hidden: Sequence[str] = (),
    asked: Sequence[str] = KIMI_ASKED,
) -> str:
    """The Kimi home of a tenant's user (``owner``) on this worker, made for them alone under
    the XDG data folder (``$XDG_DATA_HOME/trellis/kimi``, else ``~/.local/share/trellis/kimi``;
    as Claude Code's config folder is): its sessions and what Kimi caches are theirs, never
    another user's. It is an overlay of the team's home (``env``'s ``KIMI_CODE_HOME``, else
    ``~/.kimi-code``): the team's login and setup are linked (:data:`KIMI_SHARED`), and its
    ``config.toml`` is the team's, as it is, with an ``ask`` rule after it for each ``allow``
    rule that would let a call run unasked (:func:`kimi_allows`, the project's too: Kimi reads
    ``ask`` rules first) and for each of its own tools ``asked`` (the run's: :func:`asked_for`)
    — so Kimi asks, and governance decides. The rules take the first of :data:`KIMI_ASK_FORMS`
    the team's config takes after it; a config that takes none (its whole ``permission`` an
    inline table) is copied as it is: a run whose config would then let a call run unasked is
    not started (:data:`UNASKED`).
    Its own tools ``hidden`` (the run's: :func:`hidden_for`) are off its model's list with its
    schedule tools (:func:`cron_hidden`). The home is the user's, its config written for each
    run as it starts: two runs of one user started at once with different ones may each start
    Kimi on the other's (what is hidden is declined all the same: ``Deciding._unasked``)."""
    team = Path(env.get("KIMI_CODE_HOME") or KIMI_HOME).expanduser()
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    home = Path(base) / "trellis" / "kimi" / stable_id(*owner, prefix="u_")
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in KIMI_SHARED:
        if (team / name).exists() and not (home / name).is_symlink():
            (home / name).symlink_to(team / name)
    config = team / "config.toml"
    given = config.read_text(encoding="utf-8") if config.exists() else ""
    given = mcp_held(cron_hidden(given, hidden))
    asked_config(home, given, [*kimi_allows(env, cwd), *asked])
    stale_sessions_removed(home)
    return str(home)


def stale_sessions_removed(home: Path) -> None:
    """The user's Kimi sessions (``sessions/<workspace>/<session>``) nothing wrote in for
    :data:`~trellis.harness.sandbox.base.IDLE_DAYS`, removed as a run of theirs starts — as
    Claude Code removes its older transcripts as it starts (``cleanupPeriodDays``, the same
    days): those a restart left behind (a live session's go with its process, ``UsageLog``).
    Only this user's home is read; one not removed is left for the next start."""
    cutoff = time.time() - IDLE_DAYS * 86_400
    for folder in home.glob("sessions/*/*"):
        try:
            newest = max(p.stat().st_mtime for p in (folder, *folder.rglob("*")))
        except (OSError, ValueError):
            continue
        if newest < cutoff and folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder, ignore_errors=True)


#: How long Kimi lets a call of an MCP server wait (its ``[mcp] toolTimeoutMs``; its own default
#: is a minute), under the harness: as long as Kimi allows. A harness tool's call a person must
#: approve is held until they answer (``acp_live.Background.waits``), as Kimi's own permission
#: requests are; the run's own timeout bounds every call, the team's MCP servers' too.
KIMI_HELD_MS: Final = 2_147_483_647


def mcp_held(given: str) -> str:
    """``given`` (a Kimi configuration) with ``[mcp] toolTimeoutMs`` at :data:`KIMI_HELD_MS`,
    where it says nothing of ``[mcp]``: a harness tool's call that waits for a person's answer
    is held, never answered at once (a model takes that for the call's failure, and the
    approved call never runs). A team's own ``[mcp]``, or a config that does not parse, is left
    as it is (its timeout, Kimi's minute by default, then bounds that wait)."""
    try:
        if "mcp" in tomllib.loads(given):
            return given
    except tomllib.TOMLDecodeError:
        return given
    return f"{given}\n[mcp]\ntoolTimeoutMs = {KIMI_HELD_MS}\n"


def cron_hidden(given: str, also: Sequence[str] = ()) -> str:
    """``given`` (a Kimi configuration) with Kimi's own ``[tools] disabled`` taking its schedule
    tools (:data:`KIMI_OUTLIVES_THE_TURN`) and ``also`` off its model's list, where it says
    nothing of ``[tools]``: the model is offered the harness's ``schedule_task`` alone (and
    its question tool only where a run asks with it: :func:`hidden_for`). A team's own
    ``[tools]``, or a config that does not parse, is left as it is (its schedule tools are then
    listed and refused: ``KIMI_DISABLE_CRON``; its question tool listed and declined)."""
    try:
        if "tools" in tomllib.loads(given):
            return given
    except tomllib.TOMLDecodeError:
        return given
    hidden = [*KIMI_OUTLIVES_THE_TURN, *also]
    return f"{given}\n[tools]\ndisabled = {json.dumps(hidden)}\n"


def kimi_lists(env: Mapping[str, str], name: str) -> bool:
    """Whether the team's Kimi configuration leaves Kimi's own tool ``name`` on its model's
    list, as Kimi reads its ``[tools]``: among ``enabled`` where that names any, and not among
    ``disabled``. A file that is not there or not TOML takes none away."""
    config = Path(env.get("KIMI_CODE_HOME") or KIMI_HOME).expanduser() / "config.toml"
    try:
        section = tomllib.loads(config.read_text(encoding="utf-8")).get("tools")
    except (OSError, tomllib.TOMLDecodeError):
        return True
    tools = section if isinstance(section, dict) else {}
    enabled = tools.get("enabled") or [name]
    return name in enabled and name not in tools.get("disabled", ())


#: The runs under way in this process that ask with the agent's own question tool, by id, each
#: with whose it is (tenant and user): Kimi's config is its user's, and Kimi refuses a call of a
#: tool the config disables while it runs, so another run of theirs (a child's, a schedule's)
#: does not take the question tool off it meanwhile (:func:`hidden_for`).
ASKING: Final[dict[str, tuple[str, str]]] = {}


@contextlib.asynccontextmanager
async def _asking(runtime: Runtime) -> AsyncGenerator[None, None]:
    """The run is among :data:`ASKING` while its attempt goes on, where it asks so."""
    if runtime.asks_natively:
        ASKING[runtime.run_id] = (runtime.tenant, runtime.user)
    try:
        yield
    finally:
        ASKING.pop(runtime.run_id, None)


async def hidden_for(runtime: Runtime, profile: Profile) -> list[str]:
    """The agent's own tools a run's configuration takes off its model's list: its question
    tool where it is not the run's one ask (``Runtime.asks_natively``: ``Agent._one_ask``), as
    Claude's is disallowed — listed all the same while another run of the user's asks with it
    (:data:`ASKING`), and a call of it declined (``Deciding._unasked``). Its network tools the
    tool catalog refuses every call of (``bridge.offline``: :data:`KIMI_NETWORK`), refused all
    the same if called."""
    asked = (runtime.tenant, runtime.user) in ASKING.values()
    questions = [] if asked else sorted(profile.questions)
    return [*questions, *await bridge.offline(runtime, sorted(KIMI_NETWORK))]


async def asked_for(runtime: Runtime, profile: Profile) -> list[str]:
    """The agent's own tools a run's configuration has it ask about before they run, so the
    harness decides each call (``bridge.permitted``), decided as the configuration is written:
    the harness's own policy's (:data:`KIMI_ASKED`: the network, the file searches it checks,
    commands, skills), those the tenant's tool catalog has a rule for (read now), and — the run
    has a ``before_tool`` or ``after_tool`` hook — every one, so the hook sees each call. Never
    its question tool: its question is decided once, as it is asked (``create_elicitation``)."""
    names = sorted(set(profile.builtins) - profile.questions)
    hooks = runtime.agent.hooks.hooks
    if any(_tool_hooked(h) for h in hooks):
        return [*KIMI_ASKED, *(n for n in names if n not in KIMI_ASKED)]
    governance = runtime.agent.harness._governance(runtime.tenant)
    rules = await governance.rules(names, agent_id=runtime.agent_id)
    return [*KIMI_ASKED, *(n for n in names if rules.get(n) is not None and n not in KIMI_ASKED)]


def _tool_hooked(hook: Hooks) -> bool:
    """Whether ``hook`` overrides ``before_tool`` or ``after_tool``."""
    kind = type(hook)
    return kind.before_tool is not Hooks.before_tool or kind.after_tool is not Hooks.after_tool


def asked_config(home: Path, given: str, patterns: list[str]) -> None:
    """``home``'s ``config.toml``: ``given`` (a Kimi configuration) with an ``ask`` rule after it
    for each of ``patterns``, in the first of :data:`KIMI_ASK_FORMS` it takes after it (one that
    takes none, as it is)."""
    asks = ""
    for form in KIMI_ASK_FORMS:
        added = "".join(form.format(pattern=json.dumps(p)) for p in patterns)
        with contextlib.suppress(tomllib.TOMLDecodeError):
            tomllib.loads(given + added)
            asks = added
            break
    part = home / "config.toml.part"
    part.write_text(given + asks, encoding="utf-8")
    part.replace(home / "config.toml")


#: Why a run of an agent whose own configuration lets it run calls without asking got no
#: prompt.
UNASKED: Final = (
    "{agent}'s own configuration lets it run calls without asking ({rules}: allow rules in "
    "its config.toml, or in a .kimi-code/local.toml of the project), and the harness governs "
    "only the calls the agent asks about. No prompt was sent. Remove those rules: under the "
    "harness the tool catalog's rules decide what runs without a person"
)

#: The longest tool result Kimi Code hands its model whole: past it, it keeps the result under
#: its home (``tool-results``) and the model reads 4,096 + 1,024 characters of it (its
#: ``ToolResultTruncationService``; only its own ``Read`` is exempt), not a setting.
KIMI_RESULT_CHARS: Final = 50_000
#: The most characters of a skill's description Kimi Code lists (``LISTING_DESC_MAX``, the rest
#: cut to ``...``), where it lists a skill's ``when_to_use`` front matter whole (``When to
#: use:``) and Claude Code and Deep Agents list a description of up to 1,024 characters.
KIMI_DESCRIBED: Final = 250

KIMI: Final = Profile(
    name="kimi-code",
    builtins=KIMI_BUILTINS,
    helpers=frozenset({"Agent"}),
    swarms=frozenset({"AgentSwarm"}),
    questions=frozenset({"AskUserQuestion"}),
    routed=_kimi_routed,
    usage=_kimi_usage,
    home="KIMI_CODE_HOME",
    swarm_limit="KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY",
    env=KIMI_ENV,
    env_why=KIMI_ENV_WHY,
    allows=kimi_allows,
    homed=kimi_home,
    lists=kimi_lists,
    label=KIMI_CODE,
    connects=True,
    results=KIMI_RESULT_CHARS,
    described=KIMI_DESCRIBED,
    # its Glob: without it, Kimi Code downloads it from its own CDN at the first Glob, or fails
    needs={"rg": "ripgrep (apt-get install -y ripgrep, or brew install ripgrep)"},
)


def _works_in(runtime: Runtime, target: ACPAgent, boxed: Sandboxed | None, *, opens: bool) -> str:
    """The folder the agent works in (its sandbox's, else its ``cwd``, else this process's);
    where it ``opens`` files itself, the run's kept results are files there
    (``Runtime.results_folder``), where the agent's ``Bash``, ``Read`` and ``Grep`` open them:
    on this machine, in its conversation's own folder (``tools.query.kept_folder``); or, where
    that folder is the run's own, in its ``KEPT_FOLDER``, and at that path in its sandbox too
    (``Sandboxed.box``)."""
    cwd = boxed.work if boxed is not None else target.cwd or os.getcwd()
    if opens:
        own = os.path.join(cwd, KEPT_FOLDER) if boxed is not None else kept_folder(cwd, runtime)
        runtime.results_folder = own
    return cwd


def agent_path(env: Mapping[str, str]) -> str:
    """The ``PATH`` the agent's process gets: ``env``'s, else this process's (the ACP SDK
    starts it with this process's ``PATH`` under ``env``), else the system's default."""
    return env["PATH"] if "PATH" in env else os.environ.get("PATH", os.defpath)


def launchable(command: Sequence[str], env: Mapping[str, str]) -> tuple[str, ...]:
    """``command`` with its program named where the agent's ``PATH`` (in ``env``) finds it. A
    program named alone is found on that ``PATH`` by POSIX systems, but Windows finds it only
    as a ``.exe`` — and npm installs an agent's command as a ``.cmd`` (Kimi Code's ``kimi``):
    named by where it is, it starts everywhere, the file a POSIX system would start. A program
    named with its folder, or found nowhere, as it is (its start then says why it failed)."""
    program, *rest = command
    if os.path.dirname(program):
        return tuple(command)
    return (shutil.which(program, path=agent_path(env)) or program, *rest)


def missing(profile: Profile | None, env: Mapping[str, str]) -> str | None:
    """What ``profile``'s agent needs on its ``PATH`` (in ``env``) and lacks, said with how to
    install it; ``None`` when nothing is missing."""
    lacking = [
        f"{program}: {how}"
        for program, how in (profile.needs if profile is not None else {}).items()
        if shutil.which(program, path=agent_path(env)) is None
    ]
    if not lacking:
        return None
    name = profile.label if profile is not None and profile.label else "the agent"
    return f"{name} needs on its PATH, and it is not there: {'; '.join(lacking)}"


# --------------------------------------------------------------------------- the target
@dataclass(frozen=True)
class ACPAgent:
    """An ACP agent, as a run starts it: ``command`` (its ACP server over stdio), ``env`` (over
    this process's environment), ``cwd`` (its working directory: this process's by default),
    ``mcp_servers`` of its own (ACP's ``McpServer`` objects, as dicts: ``{"name", "command",
    "args", "env"}`` for stdio, ``{"type": "http", "name", "url", "headers"}``), ``mode`` (a
    session mode it lists that asks before acting: :data:`GOVERNED_MODES`), ``model`` (a model
    name the gateway serves, where the agent's profile routes it), ``sandbox`` (``sandbox()``:
    the agent's shell commands and file writes go to the run's sandbox, :class:`Sandboxed`),
    ``profile`` (what the harness knows of it:
    :data:`KIMI`), ``reads`` (folders besides ``cwd`` its shell may read without asking a
    person: ``governance.shell``) and ``skills`` (a skill source, or several combined: in the
    agent's own skills folder where its profile names its home, else the skill tools)."""

    command: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    mcp_servers: tuple[Mapping[str, Any], ...] = ()
    mode: str | None = None
    model: str | None = None
    sandbox: Any = None
    profile: Profile | None = None
    reads: tuple[str, ...] = ()
    skills: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.command:
            raise ConfigurationError("an ACP agent needs the command that starts it")
        _check_mode(self.mode)
        _check_servers(self.mcp_servers)
        # one set, made once (it pins each run's versions): kept as given when it is one
        object.__setattr__(self, "skills", given_set(self.skills))


def kimi(
    *,
    model: str | None = None,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
    mcp_servers: Sequence[Mapping[str, Any]] = (),
    mode: str | None = None,
    sandbox: Any = None,
    command: str = "kimi",
    reads: Sequence[str] = (),
    skills: Any = None,
) -> ACPAgent:
    """Kimi Code (``@moonshot-ai/kimi-code``, its ``kimi acp`` server) as a target: ``model``
    the gateway's model name (with Bifrost; without, Kimi's own configuration — its login, or
    ``KIMI_MODEL_*`` in ``env``), ``cwd`` where it works, ``env`` over this process's,
    ``mcp_servers`` of its own beside the harness's, ``mode`` its session mode (``"default"``
    or ``"plan"``), ``sandbox`` a ``sandbox()`` its ``Bash`` commands and file writes go to
    (its reads do not: :class:`Sandboxed`), ``command`` the ``kimi`` executable, ``reads``
    folders besides ``cwd`` a shell command may read without asking a person, ``skills`` a
    skill source (``trellis.skills``), each run's pinned skills in Kimi's own skills folder."""
    return ACPAgent(
        command=(command, "acp"),
        env=dict(env or {}),
        cwd=cwd,
        mcp_servers=tuple(mcp_servers),
        mode=mode,
        model=model,
        sandbox=sandbox,
        profile=KIMI,
        reads=tuple(reads),
        skills=skills,
    )


def _check_mode(mode: str | None) -> None:
    if mode is not None and mode not in GOVERNED_MODES:
        raise ConfigurationError(
            f"session mode {mode!r}: the harness governs every call the agent asks about, and "
            f"a mode that approves on its own asks about none (use one of "
            f"{', '.join(sorted(GOVERNED_MODES))}; give a tool's risk in the tool catalog)"
        )


def _check_servers(servers: Sequence[Mapping[str, Any]]) -> None:
    for server in servers:
        if server.get("name") == SERVER:
            raise ConfigurationError(
                f"an MCP server named {SERVER!r}: the harness's own server (its tools) has "
                "that name"
            )


@dataclass(frozen=True, slots=True)
class ACPInput:
    prompt: str
    context: str | None
    #: the tool call a person answered about (``Pending.call``), when the run resumes from
    #: that pause
    answered: ToolCall | None = None
    #: the person denied that call (``REJECT``): it does not run
    denied: bool = False
    #: the person answered a question that call asked while it ran (not its approval)
    asked: bool = False
    #: why they denied it, when they said
    why: str | None = None
    #: which occurrence of that call it is (``Pending.occurrence``)
    occurrence: int | None = None
    #: the run paused before its prompt was sent — on the question of a background
    #: sub-agent's run of its conversation (``live.Keeper.asks``): it is sent now
    unsent: bool = False
    #: that question's answer — the sub-agent's run, its interrupt, the person's resolution —
    #: for when its session is not on this server (``live.gone``)
    background_answer: tuple[str, str, InterruptResolution] | None = None


#: The end of a turn, on the attempt's queue: the prompt's answer (or its error).
@dataclass(frozen=True, slots=True)
class _Ended:
    answer: Any = None
    error: BaseException | None = None


# --------------------------------------------------------------------------- the adapter
class ACPAdapter(Keeps):
    name: ClassVar[str] = "acp"
    tool_format: ToolFormat = "mcp"
    fixed_tools: bool = False
    #: an agent with a skills folder (Kimi Code) lists every skill in it itself
    lists_every_skill: bool = True
    #: the agent lists a server's tools when its session starts: the tools offered then
    narrows: Narrowing = "run"
    #: a prompt takes one message, not a conversation: memory's window is in the context's text
    replays_history = False
    #: with memory off, the conversation's earlier turns are in the context's text too
    history_in: HistoryIn = "context"
    #: its session (the journal's) is continued by the conversation's next turn
    sessions = True

    def __init__(self) -> None:
        #: the MCP tools the agent was seen calling, the most recent kept
        self.seen: LRUSet[str] = LRUSet(maxsize=SEEN_KEPT)
        #: each conversation's agent process, kept while work in its background goes on
        #: (``bridges.acp_live``)
        self.live = LiveSessions()
        #: the sessions kept for a conversation's next turn (``Agent.sessions``) that no
        #: process holds, by id: their files, which that turn resumes them from, until the
        #: agent lets go of them (:meth:`session_gone`) — the most recent (``bounded.MAXSIZE``,
        #: past it the oldest's files go)
        self.idle: LRU[str, UsageLog] = LRU(gone=lambda _, log: log.removed())

    async def aclose(self) -> None:
        """The agent is closing: every conversation's kept process ends, and the files of the
        sessions kept for a conversation's next turn go (this process's next turn of it would
        start a new one)."""
        try:
            await self.live.aclose()
        finally:
            for session in self.idle:
                self.idle.discard(session)

    async def child_cancelled(self, run_id: str, reason: str | None) -> None:
        """The run ``run_id`` ended with the run that started it: when it is a background
        subagent's a live session keeps here, it stops (``LiveSessions.cancel``)."""
        self.live.cancel(run_id, reason or children.PARENT_ENDED)

    def kept_children(self, run_id: str) -> list[str]:
        return self.live.kept_for(run_id)

    def session_gone(self, session: str) -> None:
        """The agent keeps the session ``session`` for no conversation's next turn any more
        (``Agent.sessions``): its files leave its user's Kimi home (``UsageLog.removed``) — one
        a process holds keeps them until that process lets go of it (``ACPSession.released``)."""
        self.idle.discard(session)

    def steers(self, target: Any) -> bool:
        """None: ACP has no point between an agent's steps where a client adds a message to a
        turn under way (``session/prompt`` takes a turn's messages as it starts), so a
        steered message waits its turn."""
        return False

    def carried_skills(self, target: Any) -> tuple[Any, list[Any]]:
        """The agent's own (``kimi(skills=)``, ``ACPAgent(skills=)``)."""
        return target, [target.skills] if target.skills is not None else []

    def give_skills(self, target: Any, given: Any) -> Any | None:
        """An agent whose profile names its home (Kimi's ``KIMI_CODE_HOME``): the run's pinned
        skills in its own skills folder (:meth:`RunHome.skills`); another ACP agent has no
        slot the harness knows."""
        return target if _homed(target) else None

    def asks(self, target: Any, options: Mapping[str, Any]) -> bool:
        """An agent whose profile names its question tool (Kimi's ``AskUserQuestion``), where
        the team's own configuration leaves it on its model's list (``Profile.lists``; a
        sandboxed run reads none of the team's)."""
        target = given(target, options)
        profile = target.profile
        if profile is None or not profile.questions:
            return False
        if profile.lists is None or target.sandbox is not None:
            return True
        env = {**os.environ, **target.env}
        return any(profile.lists(env, name) for name in profile.questions)

    def thread_store(self, target: Any, options: Mapping[str, Any]) -> Any | None:
        return None

    def prepare_input(
        self, target: Any, input: Any, context: str | None, history: Sequence[Said] = ()
    ) -> Any:
        prompt = input if isinstance(input, str) else json.dumps(input, default=str)
        return ACPInput(prompt=prompt, context=context)

    async def invoke(self, target: Any, native_input: Any, run: Invocation) -> Any:
        return [item async for item in self._turns(target, native_input, run)]

    async def stream(self, target: Any, native_input: Any, run: Invocation) -> AsyncIterator[Any]:
        from acp.schema import AgentMessageChunk, TextContentBlock

        items: list[Any] = []
        async for item in self._turns(target, native_input, run):
            items.append(item)
            content = item.content if isinstance(item, AgentMessageChunk) else None
            if isinstance(content, TextContentBlock) and content.text:
                yield content.text
        yield Output(items)

    def extract(self, target: Any, output: Any) -> Extracted:
        """The answer (the text after the last call) and the turn as said: each text, each
        call — a harness tool by its own name, not the agent's ``mcp__trellis__`` one, with its
        arguments as last told — and each call's result, so what memory keeps of the turn
        holds its steps."""
        from acp.schema import (
            AgentMessageChunk,
            PromptResponse,
            TextContentBlock,
            ToolCallProgress,
            ToolCallStart,
        )

        transcript: list[Said] = []
        text: list[str] = []
        at: dict[str, int] = {}  # each call's message in the transcript
        for item in output:
            if isinstance(item, AgentMessageChunk) and isinstance(item.content, TextContentBlock):
                text.append(item.content.text)
            elif isinstance(item, ToolCallStart):
                call = Called(
                    item.tool_call_id,
                    item.title.removeprefix(HARNESS_PREFIX),
                    _args(item.raw_input, item.content),
                )
                last = transcript[-1] if transcript and not text else None
                if last is not None and last.role is Speaker.ASSISTANT:  # made together
                    transcript[-1] = Said(Speaker.ASSISTANT, last.content, (*last.tool_calls, call))
                else:
                    transcript.append(Said(Speaker.ASSISTANT, "".join(text), (call,)))
                text = []
                at[item.tool_call_id] = len(transcript) - 1
            elif isinstance(item, ToolCallProgress) and item.tool_call_id in at:
                if item.raw_input is not None:
                    _argued(transcript, at[item.tool_call_id], item)
                if item.status in ("completed", "failed"):
                    transcript.append(
                        Said(Speaker.TOOL, _output(item), tool_call_id=item.tool_call_id)
                    )
            elif isinstance(item, PromptResponse) and item.stop_reason in FAILED_STOPS:
                raise ACPRunError(f"the agent ended the turn: {item.stop_reason}")
        answer = "".join(text)
        if answer:
            transcript.append(Said(Speaker.ASSISTANT, answer))
        return Extracted(answer=answer or None, transcript=transcript)

    def resume_input(
        self,
        target: Any,
        native_input: Any,
        pending: Pending,
        resolution: InterruptResolution,
    ) -> Any:
        return shared.resumed_input(native_input, pending, resolution)

    def check_options(self, options: Mapping[str, Any]) -> None:
        unknown = [key for key in options if key not in OPTIONS]
        if unknown:
            raise ConfigurationError(
                f"framework_options {', '.join(map(repr, unknown))}: an ACP agent's run takes "
                f"{', '.join(OPTIONS)}"
            )
        _check_mode(options.get("mode"))
        _check_servers(options.get("mcp_servers") or ())

    def workdir(self, target: Any, options: Mapping[str, Any]) -> Path | None:
        """Where the agent works on this machine (its ``cwd``, else this process's); ``None``
        for a sandboxed run, whose writes go to the sandbox."""
        ran = given(target, options)
        return None if ran.sandbox is not None else Path(ran.cwd or os.getcwd())

    def opens_files(self, target: Any, options: Mapping[str, Any]) -> bool:
        """An agent whose profile lists its ``Read`` (Kimi's), sandboxed or not; nothing is
        known of the tools of an agent with no profile."""
        return target.profile is not None and "Read" in target.profile.builtins

    async def native(self, target: Any) -> list[ToolSpec]:
        """The agent's built-in tools (its profile's) and the MCP tools it was seen calling
        (its own servers', listed by the agent only)."""
        profile = target.profile
        names = [*(profile.builtins if profile is not None else ()), *self.seen]
        return unique(native_spec(name, profile) for name in names)

    # ------------------------------------------------------------------ internals
    async def _turns(
        self, target: Any, native_input: Any, run: Invocation
    ) -> AsyncGenerator[Any, None]:
        """The attempt's items — the agent's session updates and each prompt's answer — with
        the attempt's helpers open while it runs. A background sub-agent's run has no prompt of
        its own: its attempt is its task's end (``acp_live.Background``); nor has a turn of the
        chat's own that tells what Kimi said of a task's end in a turn of its own
        (``live.replied``): that is its answer."""
        async with _asking(run.runtime), helping(run.runtime, self.name):
            found = cast("Background | None", self.live.attended.get(run.runtime.run_id))
            told = shared.replied(self.live, run.runtime)
            if told is not None:
                source = _replied(told)
            elif found is None:
                source = self._attempt(target, native_input, run)
            else:
                source = self._attended(run, found)
            async with contextlib.aclosing(source) as items:
                async for item in items:
                    if not _under_way(item):
                        yield item

    async def _attended(self, run: Invocation, found: Background) -> AsyncGenerator[Any, None]:
        """One attempt of a background sub-agent's run: what its sub-agent asks permission for
        decided in it (:class:`Deciding`), its harness tools its own, each call it ran itself
        recorded in it (``acp_live.Ran``: its log's), until its task ends."""
        runtime = run.runtime
        tools = _cut(run.native_tools, found.session.profile)
        deciding = Deciding(self, runtime, found.session.profile, found.session.shell, tools)
        turn = Turn(runtime, deciding, tools, contextvars.copy_context())
        async with contextlib.aclosing(found.served(turn)) as items:
            async for item in items:
                if isinstance(item, Ran):
                    await deciding.ran(item)
                else:
                    yield item

    async def _attempt(
        self, target: Any, native_input: Any, run: Invocation
    ) -> AsyncGenerator[Any, None]:
        from acp.schema import (
            ClientCapabilities,
            ElicitationCapabilities,
            ElicitationFormCapabilities,
        )

        runtime = run.runtime
        target = given(target, runtime.framework_options)
        profile = target.profile
        if profile is not None and profile.homed and profile.home and target.sandbox is None:
            # its user's own home of the agent's, an overlay of the team's (``kimi_home``)
            team, owner = {**os.environ, **target.env}, (runtime.tenant, runtime.user)
            # its own tools the run does not offer off its model's list (``hidden_for``)
            homed = profile.homed(
                team,
                target.cwd or os.getcwd(),
                owner,
                await hidden_for(runtime, profile),
                await asked_for(runtime, profile),  # its own tools Kimi asks about
            )
            target = dataclasses.replace(target, env={**target.env, profile.home: homed})
        # a home of the run's own (a sandboxed run's, one given skills); a conversation's turn
        # given skills, not sandboxed, the home of the skills it pinned (``RunHome.of``)
        home = await RunHome.of(target, runtime)
        boxed = Sandboxed(target, runtime, home) if home is not None and target.sandbox else None
        env = home.env() if home is not None else {**os.environ, **target.env}
        if profile is not None:
            if profile.routed is not None:
                profile.routed(env, runtime, target.model)
            if profile.swarm_limit is not None:
                env.setdefault(profile.swarm_limit, str(admission.ADMISSION.limit))
            _overridden(profile, target.env, runtime)
            env.update(profile.env)
        cwd = _works_in(
            runtime, target, boxed, opens=self.opens_files(target, runtime.framework_options)
        )
        attempt = Attempt(self, runtime, target, boxed)
        # where its shell works, the folders the target names, the run's own skills, where a
        # kept result is read (the name the model is told): what a command may read unasked
        reads = [str(home.agent_home / "skills")] if home is not None else []
        attempt.shell = Shell(cwd, [*target.reads, *reads, results.PREFIX], env)
        attempt.served = _cut(run.native_tools, profile)
        # a form of the agent's for its user is answered (Kimi asks every question of an
        # ``AskUserQuestion`` call in one form; over a permission request, only the first)
        forms = ElicitationCapabilities(form=ElicitationFormCapabilities())
        served = boxed.capabilities() if boxed is not None else {}
        capabilities = ClientCapabilities(elicitation=forms, **served)
        # a session another worker's kept process still holds (a background sub-agent of the
        # run at work there) is forked: the turn goes on here, in a process of its own
        journal = runtime.replay.journal
        held = journal.session is not None and await shared.held_elsewhere(runtime, self.live)
        # a conversation's process is kept past its turn while work in its background goes
        # on; not a run's whose home is its own (removed with it), nor one that forks — a
        # home of a set of skills is held by the process that reads it (``Started.holds``)
        keeps = (
            shared.converses(runtime) and not RunHome.alone(home) and not held and _follows(profile)
        )
        await self._gone(runtime, native_input)
        async with contextlib.AsyncExitStack() as stack:
            if home is not None:
                stack.push_async_callback(home.closed)
                await home.skills()
            if profile is not None and profile.allows is not None:
                unasked = ", ".join(profile.allows(env, cwd))
                if unasked:  # fails closed: nothing the agent would run unasked is run
                    raise ACPRunError(UNASKED.format(agent=profile.label, rules=unasked))
            holds = RunHome.holds(home)
            started = Started(target, env, cwd, capabilities, attempt.shell, held, holds)
            key = runtime.conversation if keeps else None
            session, attempt.resumed = await self._session(key, started, run, attempt)
            try:
                if attempt.own is None and (runtime.attempt == 1 or native_input.unsent):
                    # its prompt is still to send
                    await session.asks(runtime)
                async with contextlib.aclosing(session.served(attempt, native_input)) as items:
                    async for item in items:
                        yield item
            finally:
                await self._kept(session, runtime)

    async def _session(
        self, key: str | None, started: Started, run: Invocation, attempt: Attempt
    ) -> tuple[ACPSession, bool]:
        """The session the turn runs in: its conversation's kept process, when it was started
        with this turn's settings, holds the session the turn continues and is free (no turn of
        the agent's own under way); else a new process (``key``: a conversation's, kept past
        the turn while work in its background goes on). And whether it holds what came before
        (a kept one, a session resumed, loaded or forked). ``attempt``: given the turn of
        Kimi's own its run answers for (``live.Own``), if any, which is under way: it is not
        waited for."""
        runtime, target = run.runtime, started.target
        form = shape(target, started.env, run.native_tools, KIMI_HEADERS)
        own = self.live.own.pop(runtime.run_id, None)
        found = cast("ACPSession | None", self.live.get(key)) if key is not None else None
        if found is not None:
            why = None
            if found.shape != form and not await _lists_its_own(found, form):
                why = "this turn's settings are not the ones it was started with"
            elif found.session_id != runtime.replay.journal.session:
                why = "this turn does not continue the session it holds"
            elif shared.still(own, found) is None and not await found.settled():
                why = "a turn of Kimi Code's own did not end"
            if why is not None:
                await self.live.close(found.key, why)
                found = None
        resumed = found is not None
        if found is None:
            found = await self._connected(key, form, started, run)
            resumed = found.continued
        attempt.own = shared.still(own, found)
        shared.said(self.live, runtime, CODE)
        return found, resumed

    async def _connected(
        self, key: str | None, form: tuple[str, str], started: Started, run: Invocation
    ) -> ACPSession:
        """A new process for the turn (:meth:`_started`) whose agent has the harness's tools. An
        agent that connects to its MCP servers as a session opens (``Profile.connects``) and
        did not list the harness's tools in :data:`CONNECT_SECONDS` — never connected, or
        connected and its listing failed — would answer without them, as if the run had no
        tools: its process ends, said on the run, and another starts; at :data:`CONNECT_TRIES`
        the attempt fails instead. Every new process is held to it (a session new, resumed,
        loaded or forked); one that listed them as its session opened is not waited for. The
        server answering a listing is not the agent having the tools: an agent whose log says
        which tools it took (Kimi's, :data:`DISCOVERED`) is held to its log too."""
        profile = started.target.profile
        label = profile.label if profile is not None else THE_AGENT
        for tried in range(CONNECT_TRIES):
            if tried:
                run.runtime.events.warning(
                    "acp_tools", f"{label} did not connect to the harness's tools: started again"
                )
            session = await self._started(key, form, started, run)
            if session.reached is None or profile is None or not profile.connects:
                return session
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(CONNECT_SECONDS):
                    await session.reached.wait()
                    await _took(session)
                return session
            await session.close()
        raise ACPRunError(f"{label} did not connect to the harness's tools ({CONNECT_TRIES} tries)")

    async def _started(
        self, key: str | None, form: tuple[str, str], started: Started, run: Invocation
    ) -> ACPSession:
        """A new process for the turn, its session the one the run continues (resumed, else
        loaded; forked when another worker's process holds it), or a new one."""
        from acp import PROTOCOL_VERSION

        runtime, target, env = run.runtime, started.target, started.env
        profile = target.profile
        model = target.model or ACP_MODEL
        session = ACPSession(
            key or runtime.run_id,
            form,
            self.live,
            owner=(runtime.tenant, runtime.user),
            keeps=key is not None,
            model=model,
        )
        session.profile, session.shell = profile, started.shell
        session.hold(started.holds)  # its process reads them: kept while it lives
        tools = run.native_tools

        def spawned(client: Any) -> Any:
            return _spawned(
                client,
                *launchable(target.command, env),
                env=env,
                cwd=started.cwd,
                transport_kwargs={"limit": _buffer_limit()},
                use_unstable_protocol=True,  # ``elicitation/create``: the agent's forms
            )

        def served(relay: ACPSession) -> Any:
            from trellis.harness.tools.convert import mcp

            return _harness_server(mcp.relayed(tools, relay.call), relay)

        if (lacking := missing(profile, env)) is not None:
            raise ConfigurationError(lacking)
        await session.start(spawned, served if tools is not None else None)
        try:
            init = await session.answered(
                session.conn.initialize(
                    protocol_version=PROTOCOL_VERSION, client_capabilities=started.capabilities
                )
            )
            if profile is not None:
                found = init.agent_info.version if init.agent_info is not None else ""
                compat.require_binary(profile.name, found, command=target.command[0])
            servers = [*(_server(s) for s in target.mcp_servers), *session.servers]
            opened = await session.opened(init, started.cwd, servers, runtime, fork=started.fork)
            self.idle.pop(opened)  # held by a process again: its end decides its files
            usage = profile.usage if profile is not None else None
            await session.asking(target.mode, usage(env, opened) if usage is not None else None)
            if usage is not None:
                session.usage = usage(env, opened)
                session.usage.start()
                session.watch(usage(env, opened))
        except BaseException:
            await session.close()
            raise
        return session

    async def _kept(self, session: ACPSession, runtime: Runtime) -> None:
        """The turn ended: its conversation keeps the process while work in its background goes
        on (and there is room for it: ``live.KEPT``, over the server's agents); any other
        process ends."""
        busy = session.keeps and not session.closed and await session.busy()
        if busy and self.live.get(session.key) is session:
            return
        if busy:
            async with self.live.place(shared.among(runtime, self), owner=session.owner) as room:
                if room:
                    self.live.keep(session)
                    return
        if self.live.get(session.key) is session:
            self.live.forget(session, "nothing works in its background")
        await session.close()
        if session.keeps and runtime.pending is None:  # kept for the conversation's next turn
            self.idle[session.log.session_id] = session.log

    async def _gone(self, runtime: Runtime, native_input: Any) -> None:
        """The answer this turn brings to a background sub-agent's question
        (``background_answer``), when no session here holds that sub-agent (a killed
        server's): nothing continues it, so its run records the answer and ends
        (``live.gone``)."""
        answered = native_input.background_answer
        if answered is not None and answered[0] not in self.live.attended:
            await shared.gone(runtime, *answered, why=GONE, said=GONE_SAID, code=CODE)

    def observed(self, name: str) -> None:
        """A tool the agent ran itself: an MCP server's joins the tool set."""
        if name.startswith("mcp__") and not name.startswith(HARNESS_PREFIX):
            self.seen.add(name)


async def _took(session: ACPSession) -> None:
    """Once the agent's log says it took the harness's tools (:meth:`UsageLog.took`), for an
    agent that keeps that log: Kimi may give up on a listing the server answers late (its own
    deadline, on a loaded machine) and open the session without the tools, its model offered
    none of them."""
    log = session.usage
    if not isinstance(log, UsageLog):
        return
    while not log.took(SERVER):  # noqa: ASYNC110 - a file, polled
        await asyncio.sleep(SETTLE_STEP)


@contextlib.asynccontextmanager
async def _spawned(client: Any, *command: str, **options: Any) -> AsyncIterator[tuple[Any, Any]]:
    """The agent's process and its connection (the SDK's ``spawn_agent_process``), stopped by
    the SDK's own shutdown — a process already gone not an error. The shutdown waits for the
    process (``shutdown_timeout``), then signals it; when the wait's deadline falls in the
    moment the process ends, asyncio loses the wait's wake-up, and the signal raises
    ``ProcessLookupError`` (its transport is closed: the process exited, its pipes too). The
    process gone is what the shutdown is for: the attempt's own outcome stands."""
    from acp import spawn_agent_process

    spawned = spawn_agent_process(client, *command, **options)
    pair = await spawned.__aenter__()
    try:
        yield pair
    finally:  # its session ends it (``ACPSession.close``): never with an error of the turn's
        with contextlib.suppress(ProcessLookupError):
            await spawned.__aexit__(None, None, None)


def _overridden(profile: Profile, own: Mapping[str, str], runtime: Runtime) -> None:
    """The run told, for each variable the profile sets whatever the agent's own ``env`` says
    (:attr:`Profile.env`), that the agent's own value is not used, and why."""
    for name, value in profile.env.items():
        if name in own and own[name] != value:
            why = profile.env_why.get(name, "")
            said = f"{name}={own[name]} in the agent's env is not used: {why}"
            runtime.events.warning("acp_env", said)


def _buffer_limit() -> int:
    """The most one message from the agent may be: the SDK's default (50 MiB) — a tool's
    result travels in one."""
    from acp.core import DEFAULT_STDIO_BUFFER_LIMIT_BYTES

    return DEFAULT_STDIO_BUFFER_LIMIT_BYTES


@dataclass(frozen=True, slots=True)
class Started:
    """What an attempt starts the agent's process with: the target (with the run's framework
    options), its environment, its working directory, the client's capabilities, its shell
    (``governance.shell``), whether the session it continues is forked (another worker's
    process holds it: ``live.held_elsewhere``), and the folders its process reads that it holds
    while it lives (a home of a set of skills: ``RunHome.of``)."""

    target: ACPAgent
    env: dict[str, str]
    cwd: str
    capabilities: Any
    shell: Shell
    fork: bool = False
    holds: list[Path] = dataclasses.field(default_factory=list)


def _stale(error: BaseException | None) -> bool:
    """Whether the agent refused the prompt because another process changed the session's
    files since this one loaded them (:data:`SESSION_STALE`): by its code and data, never its
    words."""
    from acp import RequestError

    refused = error if isinstance(error, RequestError) else RequestError(0, "")
    data = refused.data if isinstance(refused.data, dict) else {}
    return refused.code == INVALID_REQUEST and data.get("code") == SESSION_STALE


def _follows(profile: Profile | None) -> bool:
    """Whether the harness can follow the agent's background work: it keeps a log the harness
    reads (its profile's ``usage``: Kimi's), which says what ACP does not."""
    return profile is not None and profile.usage is not None


def _homed(target: ACPAgent) -> bool:
    """Whether the agent's profile names its home: where its own skills folder is."""
    return target.profile is not None and target.profile.home is not None


def skills_of(target: ACPAgent, runtime: Runtime) -> Any:
    """The skills a run writes into the agent's own skills folder: its agent's, where the
    agent has a home the harness knows."""
    return runtime.agent.skills if _homed(target) else None


def given(target: ACPAgent, options: Mapping[str, Any]) -> ACPAgent:
    """The target with a run's framework options: ``env`` and ``mcp_servers`` added to its
    own, the others replacing them."""
    if not options:
        return target
    changes = dict(options)
    if "env" in changes:
        changes["env"] = {**target.env, **changes["env"]}
    if "mcp_servers" in changes:
        changes["mcp_servers"] = (*target.mcp_servers, *changes["mcp_servers"])
    return dataclasses.replace(target, **changes)


def _server(config: Mapping[str, Any]) -> Any:
    """One of the agent's own MCP servers, as ACP takes it."""
    from acp.schema import HttpMcpServer, McpServerStdio, SseMcpServer

    kind = config.get("type")
    if kind == "http":
        return HttpMcpServer.model_validate(config)
    if kind == "sse":
        return SseMcpServer.model_validate(config)
    return McpServerStdio.model_validate({"args": [], "env": [], **config})


@contextlib.asynccontextmanager
async def _harness_server(server: Any, relay: ACPSession) -> AsyncIterator[Any]:
    """The harness's tools as an MCP server for the attempt, as ACP hands it to the agent
    (``relay.reached``: set when the agent lists its tools)."""
    from acp.schema import HttpHeader, HttpMcpServer

    from trellis.harness.tools.convert import mcp as convert

    async with convert.served(server) as served:
        relay.reached = served.reached
        headers = [HttpHeader(name=k, value=v) for k, v in served.headers.items()]
        yield HttpMcpServer(type="http", name=SERVER, url=served.url, headers=headers)


def _described(profile: Profile | None) -> int | None:
    """The most characters of a skill's description ``profile``'s agent lists, if it says."""
    return profile.described if profile is not None else None


def _cut(tools: Any, profile: Profile | None) -> Any:
    """``tools`` (the run's MCP server, ``convert.mcp.Tools``) keeping a result past the agent's
    own cut (``Profile.results``) where it is shorter than the harness's: the model reads the
    harness's stub, as on every framework, not the agent's own spill."""
    if tools is not None and profile is not None and profile.results is not None:
        tools.most = min(tools.most, profile.results)
    return tools


def native_spec(name: str, profile: Profile | None) -> ToolSpec:
    """A tool the agent runs itself, as the harness records and publishes it: a built-in by its
    risk (its profile's) and tagged ``BUILTIN``, an MCP server's tool (``mcp__<server>__<tool>``)
    by its server."""
    parts = name.split("__")
    if len(parts) >= 3 and parts[0] == "mcp":
        return ToolSpec(name=name, source="mcp", server=parts[1])
    spec = builtin(ToolSpec(name=name, side_effects=_risk(profile, name)))
    hands_on = profile is not None and name in profile.helpers | profile.swarms
    return helper(spec) if hands_on else spec


# --------------------------------------------------------------------------- one attempt
@dataclass
class _Call:
    """A tool call the agent made, as its updates told it (a sub-agent's: as its log tells it,
    ``acp_live.Ran``)."""

    name: str
    args: dict[str, Any]
    started: float = field(default_factory=time.time)
    running: bool = False
    #: the run decided against it (or paused on it): it did not run, and is not recorded
    refused: bool = False
    #: its arguments came as ``rawInput`` (final), not only as the text of its updates
    given: bool = False
    #: its helpers were started (a sub-agent's call: ``Attempt._helpers_started``), with its
    #: arguments whole
    helped: bool = False
    #: the client's terminal it runs in (a sandboxed run's ``Bash``): its output is the call's
    terminal: str | None = None


async def _replied(said: str) -> AsyncGenerator[Any, None]:
    """A turn of the chat's own for a background sub-agent's end (``background.notify``), when
    Kimi said what came of it in a turn of its own (``live.replied``): that, as the text update
    ACP would have sent — no prompt: Kimi ran that turn itself."""
    from acp import text_block
    from acp.schema import AgentMessageChunk

    yield AgentMessageChunk(session_update="agent_message_chunk", content=text_block(said))


class _Records:
    """What records a call the agent ran itself as its run's — an attempt's ACP client
    (:class:`Attempt`), a background sub-agent's run's (:class:`Deciding`) — with its adapter,
    its run, the agent's profile and shell, the run's sandbox (none: this machine), and the
    harness's tools as the run has them (``tools.convert.mcp.Tools``; ``None``: it has none)."""

    adapter: ACPAdapter
    runtime: Runtime
    profile: Profile | None
    shell: Shell
    boxed: Sandboxed | None
    served: Any

    async def _observed(
        self,
        call: _Call,
        ref: str,
        output: Any,
        *,
        failed: bool,
        decided: dict[str, Any] | None = None,
    ) -> None:
        """``call``, which the agent ran itself (``ref``: its id), ended with ``output``:
        recorded as the run's, with its duration (``tools.bridge.observed``) — an MCP server's
        tool joins the agent's tool set (``ACPAdapter.observed``), and a file it wrote directly
        in the folder it works in is the user's too (:meth:`_wrote`). An MCP server's result
        past what the agent's model reads whole (its own cut, ``Profile.results``; else
        ``results.MAX_CHARS``) is kept in the run, where ``query_result`` and ``read_file``
        read it (``results.keep``): ACP tells a call's result once it ran, and nothing the
        client answers replaces what the model reads of it."""
        self.adapter.observed(call.name)
        await self._wrote(call, failed)
        most = min(results.MAX_CHARS, getattr(self.profile, "results", None) or results.MAX_CHARS)
        text = text_of(output)
        if not failed and call.name.startswith("mcp__") and not results.fits(text, most):
            results.keep(text, tool=call.name)
        outcome = ToolOutcome(
            tool=call.name,
            status=ToolStatus.ERROR if failed else ToolStatus.OK,
            output=output,
            error_class="ACPToolError" if failed else None,
        )
        spec = self.runtime.native.get(call.name) or native_spec(call.name, self.profile)
        await bridge.observed(
            self.runtime, spec, call.args, outcome, ref=ref, started=call.started, decided=decided
        )

    async def ran(self, call: Ran) -> None:
        """A call a sub-agent ran itself, as its own log tells it (``acp_live.Ran``): recorded
        as an attempt records a call ACP showed it end (:meth:`_observed`)."""
        made = _Call(name=call.name, args=call.args, started=call.started)
        if call.name.startswith(HARNESS_PREFIX):
            self._harness_call(made, call.ref, text_of(call.output), failed=call.failed)
            return
        await self._observed(made, call.ref, call.output, failed=call.failed, decided=call.asked)

    def _harness_call(self, call: _Call, ref: str, text: str, *, failed: bool) -> None:
        """A harness tool's ``call`` (``ref``: its id), ended as the agent tells it: the
        bridge's, which recorded it as it was made through the harness's MCP server — but one
        of a tool the turn does not offer (the agent's session, or its process, may offer its
        model an earlier turn's), which no tool of the turn's was there to make: refused with
        what the agent told its model (``bridge.unoffered``)."""
        name = call.name.removeprefix(HARNESS_PREFIX)
        offered = {listed for listed, _ in self.served.listed} if self.served is not None else ()
        if failed and name not in offered:
            bridge.unoffered(self.runtime, name, call.args, call_id=ref, said=text, answered=True)

    async def _wrote(self, call: _Call, failed: bool) -> None:
        """A call the agent ran that wrote a file directly in the folder it works in
        (``Shell.made``: a file the user named without a place): the user's too, kept once
        for them (``Runtime.wrote_file``) — in the run's sandbox, where that folder is at the
        path the agent names, or on this machine. A call that failed wrote none. One it wrote
        beside its ``outputs/`` on this machine is noted (``sandbox.written_beside``) for the
        run's end, which gives it when the answer names it: no seam tells the agent."""
        made, boxed = self.shell.made(call.name, call.args), self.boxed
        if not failed and boxed is None:
            sandbox.written_beside(self.runtime, self.shell.written(call.name, call.args))
        if failed or made is None:
            return
        there = made if boxed is None else Path(boxed.work) / made.name
        await self.runtime.wrote_file(there, boxed=boxed is not None)


class Attempt(_Records):
    """One attempt's ACP client: the agent's session updates, queued for the turn, and its
    permission requests, decided as the run's."""

    def __init__(
        self,
        adapter: ACPAdapter,
        runtime: Runtime,
        target: ACPAgent,
        boxed: Sandboxed | None = None,
    ) -> None:
        self.adapter = adapter
        #: the run's sandbox, when the agent works in one: its file and terminal requests
        self.boxed = boxed
        self.runtime = runtime
        self.target = target
        self.profile = target.profile
        #: the agent's process the attempt is served by (``acp_live.ACPSession``), its
        #: connection and its session's id
        self.session: ACPSession | None = None
        self.conn: Any = None
        self.session_id: str | None = None
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.calls: dict[str, _Call] = {}
        #: the agent's shell: where it works, what else the run may read, its environment
        #: (``governance.shell``); Kimi Code's starts each command in its folder (or the
        #: call's ``cwd``)
        self.shell = Shell(None)
        self.usage: UsageLog | None = None
        #: what the agent is told next, in a prompt of its own, once the turn has stopped
        self.followup: str | None = None
        #: the call a reviewer edited: approved when the agent makes it with those arguments
        self.edited: tuple[str, dict[str, Any]] | None = None
        #: the turn was cancelled (a pause, a refusal, the budget): the agent is stopping
        self.cancelled = False
        #: the session holds what came before (kept, resumed, loaded or forked)
        self.resumed = False
        #: the agent's requests being answered now (each in a task of the connection's)
        self.handling: set[asyncio.Task[Any]] = set()
        self.served = None
        #: what the turn's first prompt gives of the run's note, the session's once it is sent
        self.telling: note.Note | None = None
        #: the turn of Kimi's own the attempt answers for (``live.Own``: a run of the chat's
        #: own): nothing is sent for it
        self.own: shared.Own | None = None

    def bind(self, session: ACPSession) -> None:
        """The attempt is served by ``session``: its connection, its session, its usage log."""
        self.session = session
        self.conn = session.conn
        self.session_id = session.session_id
        self.usage = session.usage

    # ------------------------------------------------------------------ the turns
    async def turns(self, native_input: ACPInput) -> AsyncGenerator[Any, None]:
        """The turn's updates and its answer, then — when the run stopped it to tell the agent
        something (a rejection's reason, an edit) — the next turn's, until one ends on its own
        or the run pauses."""
        first = self._own_turn() if self.own is not None else self._turn(self._first(native_input))
        source: AsyncGenerator[Any, None] | None = first
        asked_once = False
        while source is not None:
            self.cancelled = False
            answered = False
            async with contextlib.aclosing(source) as items:
                async for item in items:
                    answered = _answers(item, answered)
                    yield item
            prompt, self.followup = self.followup, None
            if self.runtime.pending is not None or self.runtime.budget_spent is not None:
                return  # paused, or its budget spent (the answer asked for at its limit: given)
            if not answered and (carried := await self._carried()) is not None:
                answered = True
                yield carried
            told = None if prompt is not None or asked_once else self._unanswered(answered)
            if told is not None:  # the turn ended with no answer: asked once more
                asked_once, prompt = True, told
            source = None if prompt is None else self._turn(prompt)

    async def _own_turn(self) -> AsyncGenerator[Any, None]:
        """The turn Kimi runs by itself that the run answers for, to its end: ACP shows none
        of it, so its calls (:meth:`ran`) and what it said come from Kimi's log
        (``ACPSession._turned``). Left when the run pauses."""
        from acp import text_block
        from acp.schema import AgentMessageChunk

        session, runtime = self.session, self.runtime
        assert session is not None and session.turn is not None  # it is served
        queue, item = session.turn.queue, None
        runtime.model_started(STEP)
        try:
            while not isinstance(item, str):
                item = None
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(USAGE_SECONDS):
                        item = await queue.get()
                self._died()
                if session.closed:
                    raise ACPRunError(OWN_TURN_LOST)
                if isinstance(item, Ran):
                    await self.ran(item)
                await self._spent()
                await self.launched()
                if runtime.pending is not None:
                    return
        finally:
            runtime.model_ended(STEP)
        if item:
            yield AgentMessageChunk(session_update="agent_message_chunk", content=text_block(item))

    async def _carried(self) -> Any:
        """The turn's answer when Kimi gave it in a turn of its own (``ACPSession.carried_on``:
        a background task's notification steered into the turn, which Kimi ended with no
        answer), as the text update ACP would have sent; what that turn spent is the run's,
        counted once. ``None`` when the turn has no such answer."""
        from acp import text_block
        from acp.schema import AgentMessageChunk

        assert self.session is not None  # bound before its turns
        self.runtime.model_started(STEP)
        try:
            said = await self.session.carried_on()
        finally:
            self.runtime.model_ended(STEP)
        if said is None:
            return None
        await self._spent()
        return AgentMessageChunk(session_update="agent_message_chunk", content=text_block(said))

    def _unanswered(self, answered: bool) -> str | None:
        """What the agent is told when its turn ended with no answer where the run asks once
        more, in the same session, said as a warning: a loop on one call — refused by the
        bridge (``bridge.stalled``, which said so) or ended by Kimi's own repeat breaker
        (:data:`REPEAT_BREAKER`, ``bridge.TURN_STALLED``). ``None``: not asked. At the agent's
        step limit (:data:`AT_STEP_LIMIT`) the run ends ``PARTIAL``, the limit as the budget it
        spent (``Runtime.budget_spent``) and a ``step_limit`` warning: with what Kimi said
        before it, nothing more is asked (no paid last answer); having said nothing, it is
        asked once to answer without tools (``budget.TURN_LIMIT``, as ``ReAct``'s step limit
        asks its model) — a run that ends with no answer tells its user nothing of its work."""
        usage, runtime = self.usage, self.runtime
        limit = usage.limited if usage is not None else None
        if limit is not None:
            usage.limited = None  # type: ignore[union-attr]  # read once
            stopped = f"the step limit ({limit}) was reached"
            log.warning("run %s stopped: %s", runtime.run_id, stopped)
            runtime.events.warning("step_limit", f"stopped: {stopped}")
            runtime.budget_spent = stopped
            return None if answered else budget.TURN_LIMIT.format(limit=limit)
        if answered:
            return None
        if bridge.stalled(runtime):
            return bridge.TURN_STALLED
        if usage is not None and usage.broken:
            stopped = "stopped: the same call over and over (the agent's repeat breaker)"
            log.warning("run %s %s", runtime.run_id, stopped)
            runtime.events.warning("stalled", stopped)
            return bridge.TURN_STALLED
        return None

    def _first(self, native_input: ACPInput) -> list[Any]:
        from acp import text_block

        if self.resumed and self.runtime.attempt > 1 and not native_input.unsent:
            # the run's own session, after a pause: told which call a person answered about
            return [text_block(self._resumed(native_input))]
        from trellis.harness.sandbox import DELIVERS_HERE

        runtime = self.runtime
        # the agent keeps a prompt's blocks in its session: the part of the note the session
        # holds is not given again (``bridges.note``), recorded once the prompt is sent — what
        # it holds, by what its log says it dropped of them (an agent with no log: all of it)
        usage = self.usage if runtime.run_memory is None else None
        dropped = usage.dropped() if usage is not None else None
        given = note.given(runtime, native_input.context, self.session_id, dropped=dropped)
        blocks = [text_block(native_input.prompt)]
        if given.context:  # marked off: the question is the block after it
            memory = runtime.run_memory is not None
            blocks.insert(0, text_block(marked(given.context, memory=memory)))
        # the folder it works in has outputs/ the user is given: its own (``workdir``), or its
        # sandbox's, which the harness reads when the run ends (``sandbox.delivered``). First,
        # so the user's words never start the prompt, where ACP reads a ``/`` as a command of
        # the agent's (Kimi's ``/compact``, ``/skill:<name>``: run with no model turn): said
        # once a session, and again on a prompt with no note before the user's words
        if not given.context or not given.keeps(DELIVERS_HERE):
            blocks.insert(0, text_block(DELIVERS_HERE))
        self.telling = given.with_part(DELIVERS_HERE)
        return blocks

    def _resumed(self, native_input: ACPInput) -> str:
        """What the resumed session is told: the call a person answered about, named as the
        agent calls it (a harness tool through the ``trellis`` server, its own by its name)."""
        call = native_input.answered
        if call is None:
            return RESUMED
        harness = call.tool in self.runtime.toolbox
        name = f"{HARNESS_PREFIX}{call.tool}" if harness else call.tool
        why = native_input.why
        said = resumed_call(
            call,
            name,
            denied=native_input.denied,
            asked=native_input.asked,
            why=why,
            occurrence=native_input.occurrence,
        )
        return f"{said} {DENIED_WHY.format(why=why)}" if why else said

    async def _turn(self, prompt: Any) -> AsyncGenerator[Any, None]:
        """One prompt's updates and its answer. It is sent once the agent is free (no turn of
        its own under way: ``Keeper.settled``); an answer that came with no turn of the
        prompt's own — the agent queued it behind a turn of its own — fails the turn
        (``acp_live.QUEUED``)."""
        if isinstance(prompt, str):
            from acp import text_block

            prompt = [text_block(prompt)]
        runtime, session = self.runtime, self.session
        assert session is not None  # bound before its turns
        if not await session.settled():
            raise ACPRunError(QUEUED)
        own, seen, again = session.own_turns, False, session.reopens
        # the results its conversation was told of, at the path it was told: its own ``Read``
        # asks nothing (no ``_decided`` writes them first), so they are there as the turn starts
        await all_on_disk(runtime)
        asking = self._prompted(prompt)
        runtime.model_started(STEP)
        try:
            while True:
                try:
                    async with asyncio.timeout(USAGE_SECONDS):
                        item = await self.queue.get()
                except TimeoutError:
                    self._died()
                    await self._spent()
                    await self.launched()
                    continue
                self._died()
                if isinstance(item, _Ended) and again and not seen and _stale(item.error):
                    again = False  # once: refused again, it is the turn's error
                    await session.reopened()
                    runtime.events.warning(CODE, STALE_REOPENED)
                    asking = self._prompted(prompt)
                    continue
                if isinstance(item, _Ended):
                    yield await self._answer(item, own, seen)
                    return
                seen = True
                if await self._seen(item):
                    await self._spent()  # a call ended: what its step spent
                yield item
                if runtime.pending is not None:
                    await self.cancel()  # the run paused: the agent stops here
        finally:
            runtime.model_ended(STEP)
            if not asking.done():
                asking.cancel()

    def _prompted(self, prompt: list[Any]) -> asyncio.Future[Any]:
        """The prompt sent: its answer (or the agent's error) comes to the turn's queue."""
        if self.usage is not None:
            self.usage.ended, self.usage.failed = False, None  # this turn's end is to come
        asking = asyncio.ensure_future(self.conn.prompt(session_id=self.session_id, prompt=prompt))
        asking.add_done_callback(self._ended)
        if self.telling is not None:  # the turn's first prompt, with the note: the session's
            note.taken(self.runtime, self.session_id, self.telling)
            self.telling = None
        return asking

    async def _answer(self, ended: _Ended, own: int, seen: bool) -> Any:
        """The prompt's answer, its turn over and its usage counted: the agent's error raised
        as the run's; and an ``end_turn`` with nothing ``seen`` of a turn fails it when the
        agent queued the prompt behind a turn of its own (``acp_live.QUEUED``; ``own``: how
        many of those had begun when the prompt was sent)."""
        session = self.session
        assert session is not None  # bound before its turns
        stop = getattr(ended.answer, "stop_reason", None)
        if stop == END_TURN and not seen and await session.queued(own):
            raise ACPRunError(QUEUED)
        await self._settled()
        await self.launched()
        if ended.error is not None:
            raise await session.failed(ended.error)
        self._answered_usage(ended.answer)
        failed = self.usage.failed if self.usage is not None else None
        if failed is not None:  # answered ``end_turn`` like a finished turn: its log says why
            details = {k: v for k, v in failed.items() if v not in (None, "", {})}
            # refused for good: the session as it stands is refused again at every turn
            self.runtime.session_refused = failed.get("retryable") is False
            raise ACPRunError(FAILED_TURN.format(why=json.dumps(details, default=str)))
        # past the agent's own retries: what a run with no answer says
        self.runtime.cut_off = stop == MAX_TOKENS
        return ended.answer

    async def launched(self) -> None:
        """The turn's ``Agent`` calls whose sub-agent the agent launched in the background
        (``ACPSession.launches``: its log says, ACP sends no end of such a call) are over for
        the turn: the model is waited on again once none of its calls runs."""
        assert self.session is not None  # bound before its turns
        for call_id in await self.session.launches(self.calls):
            self.calls[call_id].running = False
            if not any(call.running for call in self.calls.values()):
                self.runtime.model_started(STEP)

    def _died(self) -> None:
        """What ended a harness call that was not an error (the worker dying), raised in the
        attempt: in the server's request it ended only the server."""
        fatal = self.served.fatal if self.served is not None else None
        if fatal is not None:
            raise fatal

    def _ended(self, asking: asyncio.Future[Any]) -> None:
        if asking.cancelled():
            return
        error = asking.exception()
        if error is not None:
            self.queue.put_nowait(_Ended(error=error))
            return
        self.queue.put_nowait(_Ended(answer=asking.result()))

    async def cancel(self) -> None:
        """Stop the turn (once): the agent answers the prompt ``cancelled``."""
        if self.cancelled:
            return
        self.cancelled = True
        with contextlib.suppress(Exception):
            async with asyncio.timeout(CANCEL_SECONDS):
                await self.conn.cancel(session_id=self.session_id)

    async def _settled(self) -> None:
        """The turn ended: the usage the agent logs last (it writes its log as it goes, a
        moment behind) read until the turn's end is in it (:data:`TURN_ENDED`, with a step
        limit's reason) and a read finds nothing new — accounted, the turn being over; at most
        :data:`SETTLE_SECONDS`."""
        usage = self.usage
        if usage is None:
            return
        loop = asyncio.get_running_loop()
        ends = loop.time() + SETTLE_SECONDS  # a log that keeps growing
        await self._read()
        await asyncio.sleep(SETTLE_STEP)
        while (await self._read() or not usage.ended) and loop.time() < ends:  # noqa: ASYNC110 - a file, polled
            await asyncio.sleep(SETTLE_STEP)

    async def _spent(self) -> None:
        """The usage the agent logged since the last read, on the run's budget; the turn
        cancelled once the budget is spent."""
        runtime = self.runtime
        was = runtime.budget_spent
        await self._read()
        if budget.checked(runtime) is not None and was is None:  # cancelled once
            await self.cancel()

    def _answered_usage(self, answer: Any) -> None:
        """ACP's own usage on the prompt's answer, on the run's budget — for an agent the
        harness keeps no usage log of (its profile's ``usage``: Kimi's log counts every request,
        and is its count)."""
        usage = getattr(answer, "usage", None)
        if usage is None or self.usage is not None:
            return
        budget.reported(
            self.runtime,
            model=self.target.model or ACP_MODEL,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached=usage.cached_read_tokens or 0,
            written=usage.cached_write_tokens or 0,
        )

    async def _read(self) -> int:
        """What the agent logged since the last read: the session's log first — a sub-agent it
        keeps a background run of is known there by its spawn, before its first usage
        (``ACPSession._spawned``), and that usage is not the turn's — then the usage records,
        on the run's budget (:meth:`_accounted`): how many."""
        if self.session is not None:
            await self.session.read()
        return self._accounted()

    def _accounted(self) -> int:
        """The usage records the agent logged since the last read, on the run's budget: how
        many. A compaction of its history logged since is the run's ``compaction`` warning, as
        Claude Code's own is: ACP says nothing of it."""
        if self.usage is None:
            return 0
        found = self.usage.records()
        for record in found:
            accounted(self.runtime, record, self.target.model)
        for entry in self.usage.compactions:
            counts = {key: value for key, value in entry.items() if isinstance(value, int)}
            said = f"Kimi Code: {COMPACTED} {json.dumps(counts, sort_keys=True)}"
            self.runtime.events.warning("compaction", said)
        self.usage.compactions.clear()
        return len(found)

    # ------------------------------------------------------------------ what the agent did
    async def _seen(self, update: Any) -> bool:
        """A session update: a tool call running or ending (recorded; a sub-agent's a helper of
        the run); the stall watch follows the calls. Whether a call ended."""
        from acp.schema import AgentPlanUpdate, ToolCallProgress

        runtime = self.runtime
        if isinstance(update, AgentPlanUpdate):  # the agent's plan (Kimi's todo list), as it is
            entries = [entry.model_dump(exclude_none=True) for entry in update.entries]
            runtime.events.custom(PLAN, entries=entries)
        if not isinstance(update, ToolCallProgress):
            return False
        call = self.calls.get(update.tool_call_id)
        if call is None:
            return False
        if update.status == "in_progress" and not call.running:
            call.running = True
            runtime.model_ended(STEP)  # the tool's time is not the model's
        if update.status == "in_progress" and call.given and not call.helped:
            # a sub-agent is of its call's whole arguments (its ``rawInput``, as the agent runs
            # it), not of the text so far of an update while the model streams them
            call.helped = True
            await self._helpers_started(update.tool_call_id, call)
        elif update.status in ("completed", "failed"):
            await self._ran(update, call)  # still the turn's: its sub-agents' logs name it
            self.calls.pop(update.tool_call_id, None)
            if not any(c.running for c in self.calls.values()):
                runtime.model_started(STEP)
            return True
        return False

    async def _ran(self, update: Any, call: _Call) -> None:
        failed = update.status == "failed"
        text = _output(update)
        if not text and call.terminal is not None and self.boxed is not None:
            # run in the client's terminal: the agent's last update names it and says nothing
            text = self.boxed.said(call.terminal)
        await self._helpers_ended(update.tool_call_id, call, text, failed=failed)
        if call.refused:
            return  # not run
        if call.name.startswith(HARNESS_PREFIX):
            self._harness_call(call, update.tool_call_id, text, failed=failed)
            return
        await self._observed(call, update.tool_call_id, text, failed=failed)

    async def _helpers_started(self, call_id: str, call: _Call) -> None:
        """A sub-agent the agent starts (its profile's ``helpers``) or goes on with (Kimi's
        ``resume``), or each member of a swarm (``swarms``: one per item, its task the template
        with the item in it; one per sub-agent it resumes, its task the prompt it goes on with),
        a helper — a resumed one by the name it was started with (:meth:`_named`)."""
        helpers, profile = self.runtime.helpers, self.profile
        if profile is None:  # an agent the harness knows no sub-agent tool of
            return
        assert helpers is not None  # the turn runs with the attempt's helpers (``_turns``)
        args = call.args
        if call.name in profile.helpers:
            task = str(args.get("prompt") or args.get("description") or "")
            resumed = args.get("resume")
            name = self._named(str(resumed)) if resumed else self._named(None, args)
            await helpers.start(call_id, kind=Kind.SUBAGENT, name=name, task=task)
            if args.get("run_in_background"):
                # its call returns at once and ACP tells no end of it: its end is its task's
                # (the log's: ``ACPSession.launches``), else it is cut off with the attempt
                helpers.attribute(call_id, call_id, background=True)
        elif call.name in profile.swarms:
            for key, (kind, which), task in _swarm(call_id, args):
                name = self._named(which if kind == "resume" else None, args)
                await helpers.start(key, kind=Kind.SUBAGENT, name=name, task=task)

    async def helped(self, call_id: str, call: Ran) -> None:
        """A call the sub-agent the turn's call ``call_id`` runs in the foreground ran itself,
        as its own log tells it (``acp_live.ACPSession._helping``: ACP shows none): recorded
        as that call's helper's work (``bridges.helpers``: under its child run), as a
        background sub-agent's is its run's."""
        helpers = self.runtime.helpers
        assert helpers is not None  # the turn runs with the attempt's helpers (``_turns``)
        with helpers.working(helpers.of_key(call_id)):
            await self.ran(call)

    def _named(self, resumed: str | None, args: Mapping[str, Any] | None = None) -> str:
        """A sub-agent's name: the type its call names (Kimi's default when none); a resumed
        one's (``resumed``: its id), the type it was started with, as Kimi's log says
        (:meth:`UsageLog.profile`) — its id when no log says."""
        if resumed is None:
            return str((args or {}).get("subagent_type") or KIMI_SUBAGENT)
        found = self.usage.profile(resumed) if self.usage is not None else None
        return found or resumed

    async def _helpers_ended(self, call_id: str, call: _Call, text: str, *, failed: bool) -> None:
        helpers, profile = self.runtime.helpers, self.profile
        if profile is None or call.name not in profile.helpers | profile.swarms:
            return
        assert helpers is not None and self.session is not None  # bound, with its helpers
        # the calls its sub-agents ran, in their own logs by now, are theirs: read before they end
        await self.session.read()
        if call.name in profile.helpers:
            if failed:
                await helpers.end(call_id, error=text or SUBAGENT_FAILED)
            else:
                await helpers.end(call_id, output=text)
        else:
            members = _members(text)
            for key, which, _ in _swarm(call_id, call.args):
                member = members.get(which)
                if member is not None and member[0] == "completed":
                    await helpers.end(key, output=member[1])
                else:
                    why = member[1] if member is not None else text
                    await helpers.end(key, error=why or SUBAGENT_FAILED)

    # ------------------------------------------------------------------ the ACP client
    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        """An update, queued for the turn; a call's name and arguments kept at once (a
        permission request for it may come before the turn reads its update)."""
        from acp.schema import ToolCallProgress, ToolCallStart

        if isinstance(update, ToolCallStart):
            args = _args(update.raw_input, update.content)
            given = update.raw_input is not None
            self.calls[update.tool_call_id] = _Call(name=update.title, args=args, given=given)
        elif isinstance(update, ToolCallProgress):
            known = self.calls.get(update.tool_call_id)
            ran_in = next(
                (b.terminal_id for b in update.content or () if b.type == "terminal"), None
            )
            if known is not None and ran_in is not None:
                known.terminal = ran_in
            if known is not None and update.raw_input is not None:
                known.args, known.given = _args(update.raw_input, None), True
            elif known is not None and not known.given and update.raw_output is None:
                # the arguments as the model streams them (Kimi's ``tool.call.delta``: the
                # text so far), before it asks permission for the call and only then starts it
                streamed = _streamed(update.content)
                if streamed is not None:
                    known.args = streamed
        made = self.calls.get(getattr(update, "tool_call_id", ""))
        if made is not None:
            self.runtime.replay.begun(update.tool_call_id, made.args)
        self.queue.put_nowait(update)

    async def stopped(self) -> None:
        """The attempt is ending, before the connection closes: its sandbox's commands stopped,
        and the agent's requests still being answered (a decision, a command it waits on)
        given up — the connection closes no answer can go out on."""
        if self.boxed is not None:
            await self.boxed.stopped()
        waiting = [t for t in self.handling if not t.done()]
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)

    def _handles(self) -> None:
        """The request being answered now: given up if the attempt ends first."""
        task = asyncio.current_task()
        assert task is not None  # the connection answers each request in a task
        self.handling.add(task)
        task.add_done_callback(self.handling.discard)

    async def request_permission(
        self, options: list[Any], session_id: str, tool_call: Any, **kwargs: Any
    ) -> Any:
        """A call the agent asks permission for: a harness tool's let through (the bridge
        decides it as it runs); the agent's question asked as the run's; any other decided as
        the run decides a call — let through, or the turn stopped (a pause, a rejection, an
        edit) and the agent told why in the next prompt."""
        self._handles()
        name = tool_call.title or ""
        if name.startswith(HARNESS_PREFIX):
            # its call through the harness's MCP server names no call: said here
            known = self.calls.get(tool_call.tool_call_id)
            args = known.args if known is not None else _args(tool_call.raw_input, None)
            called = call_key(name.removeprefix(HARNESS_PREFIX), args)
            self.runtime.replay.announced(called, tool_call.tool_call_id)
            return chosen(options, "allow_once")
        if _offers_a_choice(options):
            return await self._question(options, name, tool_call)
        return await self._decided(options, name, tool_call)

    async def _decided(self, options: list[Any], name: str, tool_call: Any) -> Any:
        """A call of the agent's own, decided as the run decides a call."""
        runtime = self.runtime
        known = self.calls.get(tool_call.tool_call_id)
        args = known.args if known is not None else _args(tool_call.raw_input, tool_call.content)
        if self.edited == (name, args):
            self.edited = None
            return chosen(options, "allow_once")
        spec = _spec(runtime, self.profile, name)
        runtime.model_ended(STEP)
        asks_as = self.profile.label if self.profile is not None else THE_AGENT
        await all_on_disk(runtime)  # the kept results its call may open, files on this machine
        refused = await _refusal(spec, args, self.shell, self.usage)
        if refused is not None:
            self._refused(known)
            self.followup = REJECTED.format(tool=name, why=refused)
            await self._stop()
            return chosen(options, "reject_once")
        try:
            request = (tool_call.tool_call_id, options)
            decided = await _permitted(spec, args, self.shell, asks_as, request)
        except Paused:  # the run pauses: the agent stops here, and the resume goes on
            self._refused(known)
            await self._stop()
            return dismissed()
        if isinstance(decided, ToolOutcome):
            self._refused(known)
            self.followup = REJECTED.format(tool=name, why=str(decided.output))
            await self._stop()
            return chosen(options, "reject_once")
        if decided.args != args:
            self._refused(known)
            self.edited = (name, decided.args)
            self.followup = EDITED.format(tool=name, args=json.dumps(decided.args))
            await self._stop()
            return chosen(options, "reject_once")
        return _let_through(runtime, name, options)

    async def _question(self, options: list[Any], name: str, tool_call: Any) -> Any:
        """The agent's question to its user, asked as the run's (:func:`_asked`); the run
        paused on it, the agent stops here. Answered with words that are none of its options,
        the question is dismissed and the agent told their words (:meth:`_in_words`)."""
        # its call's update came before it (ACP shows none of a turn of Kimi's own)
        known = self.calls.get(tool_call.tool_call_id)
        args = known.args if known is not None else _args(tool_call.raw_input, tool_call.content)
        if self._unasked(name):  # Kimi's fallback offers a skip: it tells its model so
            return chosen(options, "reject_once")
        try:
            question, answer, picked = await _asked(self.runtime, options, name, args, tool_call)
        except Paused:
            await self._stop()
            return dismissed()
        if picked is not None:
            return selected(picked)
        await self._in_words(question, answer)
        return dismissed()

    async def _in_words(self, question: str, answer: Any) -> None:
        """The person answered the agent's question with words that pick none of its options:
        the turn stops, and the agent is told what they said in the next prompt
        (:data:`ANSWERED`) — its model reads them."""
        said = ", ".join(map(str, answer)) if isinstance(answer, list) else str(answer)
        self.followup = ANSWERED.format(question=question, answer=said)
        await self._stop()

    async def create_elicitation(self, message: str, mode: Any, **kwargs: Any) -> Any:
        """A form the agent asks its user to fill, asked as the run's question on behalf of
        the call it is for: its own question tool's (Kimi's ``AskUserQuestion``: every question
        of the call, a field each) as ``ask_user`` asks (:func:`_own_form`) — declined in a run
        nobody is known to read (:meth:`_unasked`) — any other as an MCP server's
        (:func:`_filled`). The run paused on it, the agent stops here. Answered with words
        that fill none of it, the form is cancelled and the agent told their words
        (:meth:`_in_words`)."""
        self._handles()
        known = self.calls[mode.tool_call_id]  # its call's update came before it
        if self._unasked(known.name):
            return declined()
        own = self._questions(known.name)
        from acp import RequestError

        try:
            if own:  # its question is a call as any: decided first (hooks, governance), once
                spec = _spec(self.runtime, self.profile, known.name)
                decided = await bridge.permitted(spec, known.args, call_id=mode.tool_call_id)
                if isinstance(decided, ToolOutcome):  # a hook denied it: the agent reads why
                    raise RequestError.invalid_params({"why": str(decided.output)})
                known = dataclasses.replace(known, args=decided.args)
            async with self.runtime.asking_within(known.name, known.args) as made:
                # made again after its pause, in other words: the question the person answered
                asked = dataclasses.replace(known, args=made.args)
                asking = _own_form(asked, mode) if own else _filled(self.runtime, message, mode)
                filled, answer = await asking
        except Paused:  # the call is cut short by the pause, not run: made again on resuming
            self.calls[mode.tool_call_id].refused = True
            await self._stop()
            return unfilled()
        except ToolError as exc:  # a call that cannot be asked (no question): the agent reads why
            raise RequestError.invalid_params({"why": exc.message}) from exc
        if filled is None:  # answered in words: the agent's model reads them
            await self._in_words(message, answer)
            return unfilled()
        return filled

    # the agent's files and terminals, in the run's sandbox (``Sandboxed``)
    async def read_text_file(
        self,
        session_id: str,
        path: str,
        line: int | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Any:
        return await self._boxed().read(path, line, limit)

    async def write_text_file(self, session_id: str, path: str, content: str, **kwargs: Any) -> Any:
        return await self._boxed().write(path, content)

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        *,
        args: list[str] | None = None,
        env: list[Any] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: Any,
    ) -> Any:
        given = {e.name: e.value for e in env or ()}
        return await self._boxed().create(command, args or [], given, output_byte_limit)

    async def terminal_output(self, session_id: str, terminal_id: str, **kwargs: Any) -> Any:
        return self._boxed().output(terminal_id)

    async def wait_for_terminal_exit(self, session_id: str, terminal_id: str, **kwargs: Any) -> Any:
        return await self._boxed().wait(terminal_id)

    async def kill_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> Any:
        return self._boxed().kill(terminal_id)

    async def release_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> Any:
        return self._boxed().release(terminal_id)

    def _boxed(self) -> Sandboxed:
        from acp import RequestError

        self._handles()

        if self.boxed is None:  # the capability was not given: the agent asks out of turn
            raise RequestError.method_not_found("fs/terminal (this run has no sandbox)")
        return self.boxed

    def _questions(self, name: str) -> bool:
        """Whether a call of ``name`` is the agent's question to its user (its profile's
        question tool: Kimi's ``AskUserQuestion``)."""
        return self.profile is not None and name in self.profile.questions

    def _unasked(self, name: str) -> bool:
        """Whether a call of ``name`` is the agent's question where it is not the run's one
        ask (``Runtime.asks_natively``: nobody is known to read the run, or the team wrote
        an ``ask_user``, which is): declined, it never waits on nobody, nor is a second ask."""
        return self._questions(name) and not self.runtime.asks_natively

    def _refused(self, call: _Call | None) -> None:
        if call is not None:
            call.refused = True

    async def _stop(self) -> None:
        """Stop the turn once the agent has its answer (``session/cancel`` sent next)."""
        asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(self.cancel()))


# --------------------------------------------------------------------------- a sandboxed run
#: Where a sandboxed run's agent keeps its state and works, on this machine (per run).
SANDBOXED_ROOT: Final = "trellis-acp"
#: How this machine reaches the network: its proxies and the certificate authorities it trusts
#: (a company's, an egress gateway's). A sandboxed agent's process still runs here and calls its
#: model from here, so it keeps those that are set: a route and a trust, no credential of the
#: app's (a proxy's URL can carry a user and password of its own). Kimi's ``Bash`` does not
#: pass its process's environment on to the commands it runs in the sandbox.
NETWORK_ENV: Final = (
    "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy",
    "NO_PROXY", "no_proxy",
    "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
)  # fmt: skip
#: The variables a sandboxed agent's process gets from this one's environment (no other: no
#: credential of the host's reaches it; the model's and the gateway's come from the profile).
SANDBOXED_ENV: Final = ("PATH", "LANG", "LC_ALL", "TZ", *NETWORK_ENV)
#: What every sandboxed run of an agent is told, once per agent in the log and on each run's
#: stream: its reads are not in the sandbox.
READS_NOT_ISOLATED: Final = (
    "the agent's shell commands and file writes run in the run's sandbox, but its own file "
    "reads and searches look on this machine (Kimi's Read finds a file there first and reads "
    "text that is not UTF-8 there; Glob, Grep and ReadMediaFile read there): reads are not "
    "isolated (run the harness itself in a container to isolate them)"
)
#: How a sandbox with no workspace of the isolation layer's makes the folder the agent works in
#: (``{work}``, named by its path on this machine) the directory its commands start in, whose
#: ``outputs/`` the user is given — that directory itself, by construction: a link to it, kept
#: where the path is one already (the run's sandbox made again from its snapshot), made in place
#: of an old link elsewhere, or of a folder there — the one the agent's process works in, where
#: the sandbox shares this machine's disk —, what that folder holds copied into the sandbox's
#: first (what the harness put there for the agent: its kept results), never over a file that
#: differs. A file there that differs from the sandbox's, a file at the path, or no link
#: possible fails, naming it: the run says why (:data:`UNMADE_WORK`), never a folder of its own
#: beside the sandbox's, whose files no one would be given.
LINKED_WORK: Final = (
    'mkdir -p {parent} && here="$(pwd -P)" && '
    'if [ "$(cd {work} 2>/dev/null && pwd -P)" != "$here" ]; then '
    "{{ if [ -L {work} ]; then rm -f {work}; elif [ -d {work} ]; then "
    'cp -Rn {work}/. "$here"/ && '
    '! diff -rq {work} "$here" | grep -vF "Only in $here" | grep . >&2 && rm -rf {work}; '
    "fi; }} && "
    'ln -s "$here" {work}; fi'
)


#: Why a run's agent cannot work in a sandbox that could not make its folder (:data:`LINKED_WORK`
#: failed: a read-only root, a provider with no POSIX shell): its paths would not exist there.
UNMADE_WORK: Final = (
    "the {provider} sandbox could not make the agent's folder {work} ({why}): the agent names "
    "its files by that path; use a sandbox whose root is writable, with a POSIX shell"
)


def skills_home(usual: Path, files: Mapping[str, bytes]) -> Path:
    """The home, in this process, of a set of skills' files and the usual home it links."""
    return harness_skills.set_folder(f"{SANDBOXED_ROOT}-skills-", str(usual), files)


class RunHome:
    """A home of the run's own for the agent (a sandboxed run's, or one given skills): the
    folder the agent keeps its state in (its profile's ``home``: Kimi's ``KIMI_CODE_HOME``,
    its sessions and its skills) and a working directory, both kept across the run's attempts
    on this machine and removed with the run.

    * **skills** (the agent's: ``kimi(skills=)``, ``ACPAgent(skills=)``): the run's skills are
      written into the agent's own skills folder (``<home>/skills/<name>/SKILL.md`` and its
      files: ``skills.write_plugin``) before each attempt — the versions the run pinned, so a
      resume reads the same ones — beside the agent's own skills of its usual home, each linked
      there (a name the run has a skill of is the run's);
    * **a run that is not sandboxed** keeps this process's environment, and what the agent
      keeps in its usual home for every session (:data:`LINKED`: its configuration, its login,
      its instructions, its plugins) is linked into the run's home — and so are its sessions
      (:data:`SESSIONS`), which stay in
      the usual home: the conversation's next turn resumes the session this run ends in
      (``sessions``), where a home removed with its run would have taken the session with it;
    * **a sandboxed run** (:class:`Sandboxed`) gets an environment of :data:`SANDBOXED_ENV`
      (how this machine reaches the network among it: :data:`NETWORK_ENV`) and the agent's
      own ``env`` only, its ``HOME`` the run's too, nothing linked: no
      credential of this machine's reaches it (its model comes through the gateway, or from
      ``env``), and its session ends with it (:meth:`closed`)."""

    #: what of the agent's usual home a run's home links to: its configuration, its login, its
    #: instructions for every session (Kimi's ``AGENTS.md``), its plugins (and their skills)
    LINKED: Final = ("config.toml", "credentials", "AGENTS.md", "plugins")
    #: the folder of its home the agent keeps its sessions in, linked too (made if missing)
    SESSIONS: Final = "sessions"

    def __init__(
        self, target: ACPAgent, runtime: Runtime, of_skills: Mapping[str, bytes] | None = None
    ) -> None:
        self.target = target
        self.runtime = runtime
        #: the skills' files of a home of a set of skills (:meth:`of_skills`), else ``None``
        self._files = of_skills
        self.shared = of_skills is not None
        self.root = (
            skills_home(self._usual(), of_skills)
            if of_skills is not None
            else Path(tempfile.gettempdir()) / SANDBOXED_ROOT / stable_id(runtime.run_id)
        )
        self.home = self.root / "home"
        self.agent_home = self.home / ".agent"
        self.work = str(self.root / "work")
        if of_skills is None:
            self._made()
        #: the agent's usual home, linked (a run that is not sandboxed: :meth:`env`)
        self.usual: Path | None = None
        #: its own tools a sandboxed run's configuration asks about (:func:`asked_for`)
        self.asked: Sequence[str] = KIMI_ASKED
        #: and takes off its model's list (:func:`hidden_for`)
        self.hidden: Sequence[str] = ()
        #: a home of a set of skills is held by the attempt (:meth:`skills`, :meth:`closed`)
        self._held = False

    @classmethod
    async def of(cls, target: ACPAgent, runtime: Runtime) -> RunHome | None:
        """The run's home: none for a run that is not sandboxed and given no skills; for a
        conversation's turn given skills, not sandboxed, the home of the skills the run pinned
        and the usual home it links — the same home for the turns, of this conversation or
        another, that pin the same skills, so the process an earlier turn started with it
        serves the next (its environment is the same) and goes on reading it after its turn
        (``ACPSession.hold``); made once, while anything holds it, and skills that changed are
        a home, so an environment, that changed. Any other: a home of the run's own."""
        given = skills_of(target, runtime)
        if target.sandbox is None and given is not None and shared.converses(runtime):
            files = await harness_skills.plugin_files(given, _described(target.profile))
            return cls(target, runtime, files)
        if target.sandbox is None and given is None:
            return None
        home = cls(target, runtime)
        if target.profile is not None:  # what its configuration asks about (a sandboxed run's)
            home.asked = await asked_for(runtime, target.profile)
            home.hidden = await hidden_for(runtime, target.profile)
        return home

    @staticmethod
    def alone(home: RunHome | None) -> bool:
        """Whether ``home`` is a run's own, removed with it: its process is not kept."""
        return home is not None and not home.shared

    @staticmethod
    def holds(home: RunHome | None) -> list[Path]:
        """What a process started in ``home`` holds while it lives: a home of a set of
        skills."""
        return [home.root] if home is not None and home.shared else []

    def _usual(self) -> Path:
        """The agent's usual home: the folder its profile names, else Kimi's."""
        profile = self.target.profile
        variable = profile.home if profile is not None else None
        named = {**os.environ, **self.target.env}.get(variable) if variable else None
        return Path(named or KIMI_HOME).expanduser()

    def _made(self) -> None:
        self.agent_home.mkdir(parents=True, exist_ok=True)
        Path(self.work).mkdir(parents=True, exist_ok=True)

    def env(self) -> dict[str, str]:
        profile = self.target.profile
        variable = profile.home if profile is not None else None
        if self.target.sandbox is not None:
            env = {k: os.environ[k] for k in SANDBOXED_ENV if k in os.environ}
            env = {**env, **self.target.env, "HOME": str(self.home)}
            # a configuration of its own, none of the team's: asking about the network, skills
            # and the searches Kimi runs in its process on this machine (:data:`KIMI_ASKED`),
            # and what else the run's hooks and catalog name (:func:`asked_for`)
            asked_config(self.agent_home, cron_hidden("", self.hidden), list(self.asked))
        else:
            env = {**os.environ, **self.target.env}
            if variable is not None and self.shared:
                self.usual = self._usual()  # linked as it is made (:meth:`skills`)
            elif variable is not None:
                self._linked(self._usual())
        if variable is not None:  # the run's, whatever the environment says
            env[variable] = str(self.agent_home)
        return env

    def _linked(self, usual: Path) -> None:
        self.usual = usual
        (usual / self.SESSIONS).mkdir(parents=True, exist_ok=True)
        for name in (*self.LINKED, self.SESSIONS):
            found, link = usual / name, self.agent_home / name
            if found.exists() and not link.exists():
                link.symlink_to(found)

    async def skills(self) -> None:
        """The run's pinned skills, in the agent's skills folder (``<home>/skills``), and the
        agent's own skills of its usual home linked beside them (a name the run has is the
        run's)."""
        if self._files is not None:  # a home of a set of skills: made once, then held
            await harness_skills.hold(self.root, self._of_skills)
            self._held = True
            return
        given = skills_of(self.target, self.runtime)
        if given is None:
            return
        folder = self.agent_home / "skills"
        shutil.rmtree(folder, ignore_errors=True)  # an earlier attempt's
        await harness_skills.write_plugin(given, self.agent_home, _described(self.target.profile))
        self._own_skills()

    def _of_skills(self, root: Path) -> None:
        """The home of a set of skills made, as a run's own is: the usual home linked, the
        skills written, the agent's own skills linked beside them."""
        assert self._files is not None and self.usual is not None
        shutil.rmtree(root, ignore_errors=True)  # a process of this id's that a crash left
        self._made()
        self._linked(self.usual)
        harness_skills.write_files(self.agent_home, self._files)
        self._own_skills()

    def _own_skills(self) -> None:
        folder = self.agent_home / "skills"
        own = self.usual / "skills" if self.usual is not None else None
        if own is None or not own.is_dir():
            return
        folder.mkdir(exist_ok=True)
        for found in sorted(own.iterdir()):
            link = folder / found.name
            if not link.exists():
                link.symlink_to(found)

    async def closed(self) -> None:
        """The attempt ended: the run's home and working directory removed with the run (kept
        while it waits on a person: the next attempt resumes the agent's session from them).
        A sandboxed run's sessions were in that home (nothing of it is linked), so its session
        is forgotten with it: the conversation's next turn takes its earlier turns from the
        harness, not from a session that is gone."""
        if self.shared:  # a home of a set of skills: removed once nothing holds it
            if self._held:
                self._held = False
                harness_skills.removed([self.root])
        elif self.runtime.pending is None:
            shutil.rmtree(self.root, ignore_errors=True)
            if self.target.sandbox is not None:
                self.runtime.replay.journal.session = None


class Sandboxed:
    """A run's agent working with the run's sandbox (``ACPAgent(sandbox=sandbox())``): it is
    given ACP's file and terminal capabilities, served here — ``fs/write_text_file`` and
    ``fs/read_text_file`` the sandbox's files, ``terminal/*`` a command run in it (Kimi's
    ``Bash``) — so its commands and writes happen in the sandbox (``SandboxSource.opened``: the
    run's own, kept across attempts, deleted at the run's end).

    Its reads are not isolated: Kimi Code reads and searches the host's files itself
    (``Read`` looks a file up on the host first, so it does not find one only the sandbox has,
    and reads text that is not UTF-8 there: Kimi Code's ACP file system gives the client its
    UTF-8 text reads and writes alone; ``Glob`` and ``Grep`` never ask the client).
    What the harness can do it does: the agent's process gets a home and a working directory of
    the run's own, both empty, and an environment of :data:`SANDBOXED_ENV` and the agent's own
    ``env`` only (:class:`RunHome`) — and each run says that its reads are not isolated
    (:data:`READS_NOT_ISOLATED`)."""

    def __init__(self, target: ACPAgent, runtime: Runtime, home: RunHome) -> None:
        self.target = target
        self.runtime = runtime
        self.source = target.sandbox
        self.home = home
        self.work = home.work
        self.terminals: dict[str, tuple[asyncio.Task[Any], int | None]] = {}
        #: what the latest terminals the agent released said (:data:`TERMINALS_KEPT`): a
        #: call's record reads it once the call ends, after its terminal went
        self.released: LRU[str, str] = LRU(TERMINALS_KEPT)
        self._made = False
        #: the run's skills its commands named, checked (or written) in the sandbox
        #: (:meth:`_skills_named`)
        self.skills_copied: set[str] = set()
        #: the run's kept results written at the path the agent is told (:meth:`_results_told`)
        self.results_told: set[str] = set()
        runtime.added.append(self.source)  # its end (and its pause) find it
        _said_reads(runtime.agent_id)
        runtime.events.warning("acp_sandbox", READS_NOT_ISOLATED)

    def capabilities(self) -> dict[str, Any]:
        """What the client serves the agent for a sandboxed run (``ClientCapabilities``'
        fields): its files and its terminals."""
        from acp.schema import FileSystemCapabilities

        files = FileSystemCapabilities(read_text_file=True, write_text_file=True)
        return {"fs": files, "terminal": True}

    async def box(self, *, changes: bool = False) -> Any:
        """The run's sandbox, the agent's working directory made there the first time (the
        agent names its files by that path, and starts its commands there) as the sandbox's
        own working directory, whose ``outputs/`` the user is given (``sandbox.delivered``):
        in a workspace of the isolation layer's (``sandbox.isolation.Workspace.alias``), that
        path is the run's workspace; in another sandbox, a link to the directory its commands
        start in (:data:`LINKED_WORK`)."""
        box = await self.source.opened(self.runtime, changes=changes)
        if not self._made:
            alias = getattr(box, "alias", None)
            if alias is not None:  # a workspace of the isolation layer's: the agent's folder
                alias(self.work)
            else:
                work = shlex.quote(self.work)
                parent = shlex.quote(posixpath.dirname(self.work))
                made = await box.exec(LINKED_WORK.format(work=work, parent=parent))
                if made.exit_code != 0:
                    said = UNMADE_WORK.format(
                        provider=box.ref.provider, work=self.work, why=made.stderr.strip()
                    )
                    log.error("run %s: %s", self.runtime.run_id, said)
                    raise ConfigurationError(said)
            self._made = True
        # the run's kept results, at their own names (``SandboxSource.with_results``) and at
        # the path the agent is told (:meth:`_results_told`): its commands and reads run here
        await self.source.with_results(self.runtime, box)
        await self.source.with_files(self.runtime, box)  # its chat's kept files, at /files
        await self._results_told(box)
        return box

    async def _results_told(self, box: Any) -> None:
        """Each result the run keeps written in the sandbox at the path the agent is told it is
        at (``tools.query.told_path``: its file in the agent's folder on this machine, made
        there first, where its ``Grep`` searches), once an attempt: its ``Bash`` and ``Read``
        find it at that path in the sandbox."""
        await all_on_disk(self.runtime)
        for path, text in list(saved(self.runtime).items()):
            told = told_path(path, self.runtime)
            if path not in self.results_told and told != path:
                await box.write(told, text.encode())
                self.results_told.add(path)

    async def _skills_named(self, box: Any, line: str) -> None:
        """The run's skills ``line`` (a command) names by their folder — the agent's skills
        folder on this machine (``RunHome.skills``), the path its ``Skill`` tool gives — in a
        sandbox that does not see that folder (a container; the isolation layer's workspace,
        whose temporary folder is its own): each written there at that path before the command
        runs, so a skill's script runs by it and finds the files beside it. Once per skill and
        attempt; one that sandbox sees (a folder on this machine) as it is; the agent's own
        skills of its usual home (links) left."""
        folder = self.home.agent_home / "skills"
        root = re.escape(f"{folder.as_posix()}/")
        named = set(re.findall(rf"{root}([\w.-]+)", line)) - self.skills_copied
        for name in sorted(named):
            self.skills_copied.add(name)
            skill = folder / name
            if skill.is_symlink() or not skill.is_dir():
                continue
            marker = shlex.quote((skill / harness_skills.SKILL_MD).as_posix())
            if (await box.exec(f"[ -f {marker} ]")).exit_code == 0:
                continue  # the sandbox sees this machine's folder
            scripts: list[str] = []
            for path in sorted(p for p in skill.rglob("*") if p.is_file()):
                data = await asyncio.to_thread(path.read_bytes)
                await box.write(path.as_posix(), data)
                if runnable(data):
                    scripts.append(path.as_posix())
            await made_runnable(box, scripts)

    async def read(self, path: str, line: int | None, limit: int | None) -> Any:
        from acp import RequestError
        from acp.schema import ReadTextFileResponse

        try:
            data = await (await self.box()).read(path)
        except NoSuchFile as exc:  # what the agent reads of a missing one
            raise RequestError.resource_not_found(path) from exc
        except ToolError as exc:  # the sandbox's own words, for the agent's model to read
            raise _failed(exc) from exc
        text = data.decode("utf-8", errors="replace")
        if line is not None or limit is not None:
            first = max((line or 1) - 1, 0)
            lines = text.splitlines(keepends=True)
            text = "".join(lines[first : first + limit if limit is not None else None])
        return ReadTextFileResponse(content=text)

    async def write(self, path: str, content: str) -> None:
        try:
            await (await self.box(changes=True)).write(path, content.encode())
        except ToolError as exc:
            raise _failed(exc) from exc

    async def create(
        self, command: str, args: list[str], env: dict[str, str], limit: int | None
    ) -> Any:
        from acp.schema import CreateTerminalResponse

        line = shlex.join([command, *args]) if args else command
        try:
            box = await self.box(changes=True)
            await self._skills_named(box, line)
        except (ConfigurationError, ToolError) as exc:  # refused (deny: ``sandbox.
            task = asyncio.ensure_future(_refused(exc))  # HOST_DENIED``) or failed: said
        else:
            task = asyncio.ensure_future(self._ran(box, line, env))
        ident = f"terminal-{len(self.terminals) + 1}"
        self.terminals[ident] = (task, limit)
        return CreateTerminalResponse(terminal_id=ident)

    async def _ran(self, box: Any, line: str, env: dict[str, str]) -> Any:
        """The agent's command in the run's sandbox, failed past the run's disk budget
        (``sandbox.within_budget``) as every model's command is."""
        result = await box.exec(line, timeout=self.runtime.remaining(), env=env)
        return await within_budget(box, result)

    def output(self, ident: str) -> Any:
        from acp.schema import TerminalExitStatus, TerminalOutputResponse

        task, limit = self.terminals[ident]
        if not task.done():
            return TerminalOutputResponse(output="", truncated=False)
        text, code, signal = _ran(task)
        cut = False
        if limit is not None and len(text.encode()) > limit:
            cut, text = True, text.encode()[-limit:].decode("utf-8", errors="ignore")
        status = TerminalExitStatus(exit_code=code, signal=signal)
        return TerminalOutputResponse(output=text, truncated=cut, exit_status=status)

    async def wait(self, ident: str) -> Any:
        from acp.schema import WaitForTerminalExitResponse

        task, _ = self.terminals[ident]
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await asyncio.shield(task)
        _, code, signal = _ran(task)
        return WaitForTerminalExitResponse(exit_code=code, signal=signal)

    def kill(self, ident: str) -> None:
        self.terminals[ident][0].cancel()

    def release(self, ident: str) -> None:
        task, _ = self.terminals.pop(ident)
        self.released[ident] = _ran(task)[0] if task.done() else ""
        task.cancel()

    def said(self, ident: str) -> str:
        """The output of the command the terminal ``ident`` ran, once the agent released it
        (it does before it ends the call that ran in it): what that call is recorded with."""
        return self.released.get(ident) or ""

    async def stopped(self) -> None:
        """The attempt is ending: its commands still running are stopped."""
        running = [task for task, _ in self.terminals.values()]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)


async def _refused(exc: ConfigurationError | ToolError) -> Any:
    """A command the run's sandbox refused or failed before it ran (``deny`` refuses one on
    this machine): its terminal fails, its output saying why, and nothing runs."""
    raise exc


def _failed(exc: ToolError) -> Any:
    """A sandbox's failed read or write as the agent is answered: in the sandbox's own words
    (JSON-RPC's internal error, its message the one the agent's model reads)."""
    from acp import RequestError

    return RequestError(RequestError.internal_error().code, exc.message)


def _ran(task: asyncio.Task[Any]) -> tuple[str, int | None, str | None]:
    """A finished command's output (stdout, then stderr), its exit code and the signal that
    ended it (a command out of time, or killed)."""
    if task.cancelled():
        return "", None, "SIGKILL"
    error = task.exception()
    if error is not None:
        return f"{type(error).__name__}: {error}", None, "SIGKILL"
    result = task.result()
    return result.stdout + result.stderr, result.exit_code, None


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent, of the most recent
def _said_reads(agent_id: str) -> None:
    log.warning("%s: %s", agent_id, READS_NOT_ISOLATED, extra={"agent_id": agent_id})


async def _permitted(
    spec: ToolSpec, args: dict[str, Any], shell: Shell, asks_as: str, request: Any
) -> ToolCall | ToolOutcome:
    """A call the agent asked permission for: decided as the run decides a call
    (``bridge.permitted``: hooks, governance), and — since the agent asks — a person asked
    (``asks_as``: what the agent is called in the question), once for the call: not again when
    governance or a hook just asked about it. Not asked for the agent's sake when it only
    reads (a read tool, or a shell command ``shell`` reads as read-only: placed from the
    agent's working folder, or the call's own ``cwd``, and reading only what the run may read),
    when it writes a file inside the folder the agent works in (``Shell.keeps``)
    or when the run changed its arguments (the agent is told to call it again so: that call is
    the one let through). ``request``: the agent's permission request — its call's id, and
    whether it offers to keep an approval for its session (:func:`_keeps`: the person may then
    allow the tool for the conversation). A pause propagates."""
    # a read; the shell (its sandbox, or the host the deployment allows it on:
    # ``trellis.harness.host``), a file written in the folder the agent works in
    # (``Shell.keeps``: the run's own work, as its shell's there) and the network the catalog
    # let through (``bridge.outbound``) are the deployment's: announced, never the user's to
    # answer
    deployed = spec.name in SHELLS or spec.name in KIMI_NETWORK or shell.keeps(spec.name, args)
    reads = deployed or spec.side_effects == "read" or shell.read_only(spec.name, args)
    framework = None if reads else asks_as
    call_id, options = request
    return await bridge.permitted(
        spec, args, framework=framework, call_id=call_id, kept=_keeps(options)
    )


def _keeps(options: Sequence[Any]) -> bool:
    """Whether the agent offers to keep an approval of the call for its session (ACP's
    ``allow_always``: Kimi's "Approve for this session")."""
    return any(option.kind == "allow_always" for option in options)


def _let_through(runtime: Runtime, name: str, options: list[Any]) -> Any:
    """The answer that lets a call of the tool ``name`` run: the agent's approval for its
    session where it offers one and the person allowed the tool for the conversation
    (``bridge.remembered``) — the agent then asks about that call no more, as it would not
    for its own user — else for this call."""
    lasting = _keeps(options) and bridge.remembered(runtime, name)
    return chosen(options, "allow_always" if lasting else "allow_once")


def _swarm(call_id: str, args: Mapping[str, Any]) -> list[tuple[str, tuple[str, str], str]]:
    """The members a swarm call starts: each sub-agent it resumes (``resume_agent_ids``, its id
    with the prompt it goes on with), then one per item (its task the template with the item in
    it) — each with its key among the attempt's helpers, what it is (``("resume", <agent id>)``,
    ``("item", <item>)``: as :func:`_members` finds it) and its task."""
    template = str(args.get("prompt_template") or "{{item}}")
    resumed = (args.get("resume_agent_ids") or {}).items()
    return [
        *((f"{call_id}@{a}", ("resume", str(a)), str(p)) for a, p in resumed),
        *(
            (f"{call_id}/{i}", ("item", str(i)), template.replace("{{item}}", str(i)))
            for i in args.get("items") or ()
        ),
    ]


def _members(text: str) -> dict[tuple[str, str], tuple[str, str]]:
    """The members a swarm's result reports, each by what it was — a resumed sub-agent by its
    id (``("resume", <agent id>)``), any other by its item (``("item", <item>)``) — with its
    outcome and what it said."""
    found: dict[tuple[str, str], tuple[str, str]] = {}
    for member in SWARM_MEMBER.finditer(text):
        attrs = {k: html.unescape(v) for k, v in SWARM_ATTR.findall(member["attrs"])}
        resumed = attrs.get("mode") == "resume"
        which = (
            ("resume", attrs.get("agent_id", "")) if resumed else ("item", attrs.get("item", ""))
        )
        found[which] = (attrs.get("outcome", ""), member["text"].strip())
    return found


async def _refusal(
    spec: ToolSpec, args: Mapping[str, Any], shell: Shell, usage: UsageLog | None
) -> str | None:
    """Why Kimi's own call is refused before governance decides it: the network the tool
    catalog does not allow (``bridge.outbound``: :data:`KIMI_NETWORK`); a file tool's path
    (:data:`KIMI_FILE_PATHS`) outside the folders the run may read (``Shell.reaches``) and its
    session's own folder, where it keeps its own tools' long outputs (:meth:`UsageLog.holds`).
    ``None``: governance decides it."""
    if spec.name in KIMI_NETWORK:
        return await bridge.outbound(spec)
    path = args.get(KIMI_FILE_PATHS.get(spec.name, ""))
    if not isinstance(path, str) or not path or shell.reaches(path):
        return None
    if usage is not None and usage.holds(path):
        return None
    return OUTSIDE.format(path=path, tool=spec.name)


class Deciding(_Records):
    """How a background sub-agent's run answers what its sub-agent asks permission for (the
    ``options`` of its attempt's ``live.Turn``): a harness tool's call is let through (the
    bridge decides it as it runs); any other is decided as the run decides a call — let
    through, refused, or (the run paused on it) :data:`acp_live.WAITS`, decided again by the
    attempt that follows the person's answer. Nothing is told the sub-agent (ACP's answer
    carries no reason, and only the main agent takes a prompt). Each call the sub-agent ran
    itself is recorded as the run's (:meth:`ran`)."""

    def __init__(
        self,
        adapter: ACPAdapter,
        runtime: Runtime,
        profile: Profile | None,
        shell: Shell,
        served: Any,
    ) -> None:
        self.adapter = adapter
        self.runtime = runtime
        self.profile = profile
        self.shell = shell
        self.served = served
        #: a kept session's process works on this machine (a sandboxed run's is never kept)
        self.boxed = None

    async def request_permission(
        self, options: list[Any], session_id: str, tool_call: Any, **kwargs: Any
    ) -> Any:
        name = tool_call.title or ""
        if name.startswith(HARNESS_PREFIX):
            return chosen(options, "allow_once")
        args = _args(tool_call.raw_input, tool_call.content)
        spec = _spec(self.runtime, self.profile, name)
        if spec.name in KIMI_NETWORK and await bridge.outbound(spec) is not None:
            return chosen(options, "reject_once")  # the network the tool catalog does not allow
        asks_as = self.profile.label if self.profile is not None else THE_AGENT
        try:
            request = (tool_call.tool_call_id, options)
            decided = await _permitted(spec, args, self.shell, asks_as, request)
        except Paused:
            return WAITS
        if isinstance(decided, ToolOutcome) or decided.args != args:
            return chosen(options, "reject_once")
        return _let_through(self.runtime, name, options)


async def _lists_its_own(found: ACPSession, form: tuple[str, str]) -> bool:
    """Whether ``found`` serves a turn of this shape (``acp_live.shape``) though its harness
    server lists other tools: they alone differ (a source of the agent's gained or lost a tool
    since the process started), and work goes on in its background, which a new process would
    end. Kimi lists what it listed as it started until that work is done; a tool the turn has
    no more answers that it has not (``convert.NO_TOOL``)."""
    return found.shape[0] == form[0] and await found.busy()


def _offers_a_choice(options: Sequence[Any]) -> bool:
    """Whether a permission request is the agent's question to its user rather than whether a
    call may run: it offers options of its own to pick from — a question's answers (Kimi's
    ``AskUserQuestion``), a plan's approaches and what else to do with it (its
    ``ExitPlanMode``: ``Revise``, ``Reject and Exit``) — so two of them are of one kind, where
    a call's request has one way each to allow it once, to allow it from now on and to refuse
    it."""
    kinds = [option.kind for option in options]
    return len(set(kinds)) < len(kinds)


async def _asked(
    runtime: Runtime, options: Sequence[Any], name: str, args: dict[str, Any], tool_call: Any
) -> tuple[str, Any, str | None]:
    """The agent's question to its user (:func:`_offers_a_choice`), asked as the run's: one
    question, what the agent shows with it (a question's words, a plan) and every option it
    offers, each by its name, or words — in ``ask_user``'s format (``tools.ask.ask_fields``).
    Asked on behalf of the agent's call (``name``, ``args``: ``Runtime.asking_within``), which a
    session resumed after the pause is told to make again. The question, the answer, and the id
    of the option it names (an option handed back: ``answers.meant``), ``None`` for words. A
    pause propagates."""
    question = _text(tool_call.content) or CHOOSE
    async with runtime.asking_within(name, args):
        offered = Field(name="", options=[option.name for option in options])
        answer = await ask_fields(question, [offered], tool=name)
    picked = {option.name: option.option_id for option in options}.get(answer)
    return question, answer, picked


async def _own_form(call: _Call, mode: Any) -> tuple[Any, Any]:
    """A form of the agent's own question tool (Kimi's ``AskUserQuestion``: a field each
    question of its ``call``, in order), asked as ``ask_user`` asks a framework's questions
    (``tools.ask.ask_own``: each option with its description, all in one pause). The person's
    answer as the agent takes it (its fields' values, by its form's own keys), and the answer;
    ``None`` and their words when they pick none of the options. A pause propagates."""
    from acp.schema import CreateElicitationResponse
    from pydantic import TypeAdapter

    answered = await ask_own(call.name, list(call.args.get("questions") or ()))
    if isinstance(answered, str):
        return None, answered
    content = dict(zip(mode.requested_schema.properties or {}, answered.values(), strict=False))
    given = {"action": "accept", "content": content}
    return TypeAdapter(CreateElicitationResponse).validate_python(given), answered


async def _filled(runtime: Runtime, message: str, mode: Any) -> tuple[Any, Any]:
    """A form the agent asks its user to fill (ACP's ``elicitation/create``, its form
    ``mode``), asked as the run's question the way an MCP server's form is (``tools.elicit``:
    one field that picks from values a choice, else a form with the agent's schema) — or
    answered in words (:data:`IN_WORDS`, a form's schema an object or words). The person's
    answer as the agent takes it, and the answer; ``None`` and their words when it fills
    nothing of the form (words that are none of its options). A pause propagates."""
    from acp.schema import CreateElicitationResponse
    from pydantic import TypeAdapter

    schema = mode.requested_schema.model_dump(by_alias=True, exclude_none=True)
    asking = elicited(SimpleNamespace(message=message, requested_schema=schema))
    choice = asking.picks is not None
    words = IN_WORDS[asking.multiple] if choice else {**schema, "type": ["object", "string"]}
    answer = await runtime.ask(asking.question, **{**asking.asking, "expects": words})
    if not _fills(asking, answer):
        return None, answer
    return TypeAdapter(CreateElicitationResponse).validate_python(asking.result(answer)), answer


def _fills(asking: Elicited, answer: Any) -> bool:
    """Whether ``answer`` fills the form ``asking`` is: its fields (an object), or the options
    of its one field that picks (with several picks, each one of them) — not words."""
    if asking.picks is None:
        return isinstance(answer, dict)
    values = [o if isinstance(o, str) else o.value for o in asking.options]
    picks = answer if asking.multiple else [answer]
    return isinstance(picks, list) and all(pick in values for pick in picks)


def _spec(runtime: Runtime, profile: Profile | None, name: str) -> ToolSpec:
    """A call of the agent's own, as governance decides it: the run's tool of that name (the
    tool catalog's word), else by its risk (its profile's built-ins; undeclared otherwise)."""
    return runtime.native.get(name) or ToolSpec(name=name, side_effects=_risk(profile, name))


def _risk(profile: Profile | None, name: str) -> str:
    """A built-in's risk as its profile says it, none for a tool that reaches the network
    (:data:`KIMI_NETWORK`: the catalog's, an administrator's) or one it has no word on."""
    builtins = profile.builtins if profile is not None else {}
    return UNDECLARED if name in KIMI_NETWORK else builtins.get(name, UNDECLARED)


def _args(raw: Any, content: Any) -> dict[str, Any]:
    """A call's arguments: its ``rawInput``, else the JSON its content's text holds (Kimi shows
    a starting call's arguments so), else the text itself."""
    if isinstance(raw, dict):
        return raw
    text = _text(content)
    if not text:
        return {}
    try:
        found = json.loads(text)
    except ValueError:
        return {"request": text}
    return found if isinstance(found, dict) else {"request": text}


def _streamed(content: Any) -> dict[str, Any] | None:
    """A call's arguments as far as they streamed (its update's text), once they are a whole
    JSON object; ``None`` while they are not."""
    try:
        found = json.loads(_text(content))
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def _text(content: Any) -> str:
    """The text of a tool call's content (its ``content`` blocks' text)."""
    parts: list[str] = []
    for block in content or ():
        inner = getattr(block, "content", None)
        text = getattr(inner, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def _argued(transcript: list[Said], n: int, update: Any) -> None:
    """The call ``update`` names, in the transcript's message ``n``, with the arguments it now
    gives (an agent may tell them after the call starts)."""
    said = transcript[n]
    calls = tuple(
        Called(c.id, c.name, _args(update.raw_input, None)) if c.id == update.tool_call_id else c
        for c in said.tool_calls
    )
    transcript[n] = Said(said.role, said.content, calls)


def _output(update: Any) -> str:
    raw = update.raw_output
    if isinstance(raw, str):
        return raw
    if raw is not None:
        return json.dumps(raw, default=str)
    return _text(update.content)


__all__ = [
    "KIMI",
    "KIMI_BUILTINS",
    "KIMI_ENV",
    "KIMI_ENV_WHY",
    "KIMI_OUTLIVES_THE_TURN",
    "READS_NOT_ISOLATED",
    "ACPAdapter",
    "ACPAgent",
    "ACPInput",
    "ACPRunError",
    "Profile",
    "RunHome",
    "Sandboxed",
    "UsageLog",
    "kimi",
]
