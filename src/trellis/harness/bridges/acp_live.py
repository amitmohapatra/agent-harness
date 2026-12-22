"""A conversation's ACP agent process (Kimi Code's ``kimi acp``), kept between its turns while
work in its background is under way — Kimi's ``Agent(run_in_background=true)``, a ``Bash``
command it runs in the background — so that work finishes. What it shares with Claude's live
session (``bridges.claude_live``) is ``bridges.live``'s: its relays, its background runs' records
(holds, ``Helpers.detached``), the idle and settle rules; here is what ACP needs of its own.

* **One process for the attempt, kept when work goes on.** Every attempt runs in an
  :class:`ACPSession` (``adapters.acp``): the agent's process, its connection and the harness's
  MCP server, each request of the agent's relayed to the turn being served (its
  ``adapters.acp.Attempt``). A conversation's turn that ends with a task still at work — or
  Kimi's own turn for one that ended, under way or due — leaves the process to its
  conversation (``live.LiveSessions``) instead of ending it, and the next turn is served by it.
  Any other ends it, as an attempt always did: a run of no conversation, a sandboxed run, one
  given skills (a home of the run's own, removed with it), a turn whose session another
  worker's process holds (it forks it: ``live.held_elsewhere``).
* **What ACP does not show.** Kimi's ACP server forwards only the events of the turn the
  current prompt started (``driverFor`` in its ACP server): a background sub-agent's work, the
  turn Kimi runs by itself when a task ends (its notification, which its own context keeps for
  the next prompt), and anything after a prompt's answer never reach the client. What the
  harness reads of them is Kimi's log of the session (``adapters.acp.UsageLog``: the
  ``agents/<id>/wire.jsonl`` its usage is read from), as it is written (:meth:`ACPSession.read`):
  a task's start and end (``task.started``, ``task.terminated``; a sub-agent's last word,
  ``subagent.completed``), the main agent's turns (``turn.prompt`` — one whose ``origin`` is
  not the ``user`` is Kimi's own — and ``turn.ended``), whose a permission request is
  (``interaction.request``: ACP's names no agent), what each sub-agent spends and the calls it
  runs itself (``tool.call``, ``tool.result``: :data:`LOOP_EVENT`). A task's
  notification Kimi steered into the user's turn (``prompt.steered``) ends that turn with no
  answer: what Kimi's own turn for it says is that turn's answer
  (:meth:`ACPSession.carried_on`); what its own turn for a task that ended with the chat idle
  says reaches the person in a turn of the chat's own, once the task's run ended
  (:meth:`Background.told`, ``live.Kept.replied``).
* **One prompt at a time.** A prompt sent while Kimi runs a turn of its own is queued behind
  it: Kimi answers ``end_turn`` at once and runs it later, unseen. So a prompt waits until the
  log shows Kimi idle (``Keeper.settled``); a prompt Kimi queued anyway fails the turn saying
  so (:data:`QUEUED`), never an empty answer taken for its own.
* **A background sub-agent's run** (:class:`Background`): its permission requests — approvals
  are the session's, not a turn's: Kimi asks whenever they come — are decided in its run's
  attempt (``adapters.acp.Deciding``), turn or no turn; a call that asks a person pauses that
  run, asked in the conversation's next turn. What it spends is its run's, and so are the
  calls it runs itself, recorded there as its own log tells them (:meth:`Background.logged`);
  its end is the log's. ACP has no way to stop one task: a run that ends before its task leaves
  the task at work, refused whatever it asks, until it ends or the session closes.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import time
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Hashable,
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final

from trellis.harness import budget, skills
from trellis.harness.asking import RunCancelled
from trellis.harness.bounded import LRU
from trellis.harness.bridges import live
from trellis.harness.bridges.helpers import ATTRIBUTED_SECONDS
from trellis.harness.bridges.live import (
    COMPLETED,
    FAILED,
    OVER,
    UNATTENDED,
    Keeper,
    Kept,
    Left,
    LiveSessions,
    Turn,
    apart,
)
from trellis.harness.tools.convert import MCP_PREFIX, WAITING

if TYPE_CHECKING:
    from trellis.harness.runtime import Runtime

#: Why a background sub-agent's run ended with its session, and when its task was stopped
#: while it waited for a person.
LOST: Final = (
    "Kimi Code's session was closed ({why}): the background sub-agent's task was stopped with it"
)
STOPPED: Final = "the background sub-agent's task was stopped in Kimi Code"
#: Why an attempt of a background sub-agent's run failed when the session's process ended.
ENDED: Final = "Kimi Code's process ended before the background sub-agent's task did"
#: Why a background sub-agent's run whose question was answered on a server its session is not
#: on ended, and what the turn that took the answer is told (``live.gone``).
GONE: Final = (
    "the background sub-agent's Kimi Code session is not on the server the answer reached (it "
    "ended with the server that held it, or lives on another): the answer cannot continue its "
    "task, which is gone from here"
)
GONE_SAID: Final = (
    "A background sub-agent's question was answered, but its Kimi Code session is gone (the "
    "server that held it stopped): its task cannot go on, and its run ended."
)
#: Why a turn whose prompt Kimi queued behind a turn of its own failed.
QUEUED: Final = (
    "Kimi Code was running a turn of its own (for a background task's end) when this turn's "
    "prompt reached it: it queued the prompt behind that turn and runs it out of the "
    "harness's sight, so this turn cannot be followed"
)
#: The harness's MCP server, as the agent names its tools.
HARNESS_PREFIX: Final = MCP_PREFIX
#: How often the agent's usage log is read while a turn runs (and the budget checked).
USAGE_SECONDS: Final = 0.5
#: The first wait between two reads of Kimi's log for a line it is about to write.
LOG_STEP: Final = 0.05
#: The most a cancelled turn waits for the agent to say it stopped.
CANCEL_SECONDS: Final = 5.0
#: The last of the agent's stderr kept, for the error of a process that ended mid-turn.
STDERR_TAIL: Final = 4096
#: Why a run failed before its first prompt: the agent's log does not say its session is in
#: the mode the harness set, asking before a call.
UNGOVERNED: Final = (
    "the agent's session mode was set to {wanted!r}, but its log says the session is in "
    "{found!r} with the permission mode {alone!r} (None: it asks before a call). The harness "
    "governs only the calls the agent asks about, so no prompt was sent: check the agent's own "
    "configuration (Kimi's default_permission_mode)"
)
#: What the session says on a run's stream is under this code.
CODE: Final = "acp_session"
#: Kimi's statuses of a task that ended (``task.terminated``): it completed; it was stopped
#: (``killed``); any other, it failed.
TASK_COMPLETED: Final = "completed"
TASK_KILLED: Final = "killed"
#: A request relayed to a background sub-agent's run that its run paused on
#: (``adapters.acp.Deciding``): it waits for the attempt that follows the person's answer.
WAITS: Final = object()
#: The lines of an agent's log that tell of a call it runs itself, as Kimi 2.6.2 and 2.8.1
#: write them: its word on the call's approval (``result.decision``: ``approved``, else it did
#: not run the call), then its step's events (its wire writer's ``writeLoopEvent``), the call's
#: start (``tool.call``: ``turnId``, ``toolCallId``, ``name``, ``args``) and its end
#: (``tool.result``: ``toolCallId``, ``result.output``, ``result.isError``).
APPROVAL_RESULT: Final = "permission.record_approval_result"
APPROVED: Final = "approved"
LOOP_EVENT: Final = "context.append_loop_event"
#: The line of an agent's log a model request's usage is on.
USAGE_RECORD: Final = "usage.record"
#: The line of the main agent's log Kimi writes when it spawns a sub-agent, before the
#: sub-agent's first model request (``emitAgentRunSpawned``): its id (``subagentId``), the call
#: it is of (``parentToolCallId``: ACP's id less its turn) and whether it runs in the
#: background (``runInBackground``).
SPAWNED: Final = "subagent.spawned"
TOOL_CALL: Final = "tool.call"
TOOL_RESULT: Final = "tool.result"


class ACPRunError(RuntimeError):
    """The agent ended the turn as failed, or its process ended in the middle of it."""


def accounted(runtime: Runtime, record: Mapping[str, Any], model: str | None) -> None:
    """One model request's usage, as the agent's log records it (``usage.record``), on
    ``runtime``'s budget, under ``model`` (else the log's)."""
    usage = record["usage"]
    cached = int(usage.get("inputCacheRead") or 0)
    written = int(usage.get("inputCacheCreation") or 0)
    budget.reported(
        runtime,
        model=model or str(record.get("model") or "kimi"),
        input_tokens=int(usage.get("inputOther") or 0) + cached + written,
        output_tokens=int(usage.get("output") or 0),
        cached=cached,
        written=written,
    )


def chosen(options: list[Any], kind: str) -> Any:
    """The answer choosing the first option of ``kind`` (``allow_once``, ``reject_once``);
    the agent's question cancelled when it offers none."""
    for option in options:
        if option.kind == kind:
            return selected(option.option_id)
    return dismissed()


def selected(option_id: str) -> Any:
    """The answer to a permission request that chooses its option ``option_id``."""
    from acp.schema import AllowedOutcome, RequestPermissionResponse

    outcome = AllowedOutcome(outcome="selected", option_id=option_id)
    return RequestPermissionResponse(outcome=outcome)


def dismissed() -> Any:
    """The answer to a permission request that chooses none of its options (ACP's
    ``cancelled``): the turn is being stopped."""
    from acp.schema import DeniedOutcome, RequestPermissionResponse

    return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))


def _shown(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """What Kimi shows its own user of the call a permission request is for (the ``display``
    of its log's ``interaction.request``: a command whole with the folder it runs in, a file's
    path and content, a URL...), less what kind of display it is; ``None`` when it shows
    nothing."""
    display = (request.get("request") or {}).get("display") or {}
    return {key: value for key, value in display.items() if key != "kind"} or None


def unfilled() -> Any:
    """The answer to a form the agent asked its user to fill that nobody fills now (ACP's
    ``cancel``): the turn is being stopped, or nothing is there to ask."""
    from acp.schema import CancelElicitationResponse

    return CancelElicitationResponse(action="cancel")


def declined() -> Any:
    """The answer to a form the agent asked its user to fill that nobody is there to answer
    (ACP's ``decline``): the agent tells its model so, in its own words, and goes on."""
    from acp.schema import DeclineElicitationResponse

    return DeclineElicitationResponse(action="decline")


def _of_its_work(entry: Mapping[str, Any]) -> bool:
    """Whether a line of a sub-agent's log is of its work, which its run takes
    (:meth:`Background.logged`): what a model request spent (:data:`USAGE_RECORD`), or a call
    it runs itself — Kimi's word on its approval (:data:`APPROVAL_RESULT`), its start or its end
    (:data:`LOOP_EVENT`)."""
    event = entry.get("event") or {}
    if entry.get("type") == LOOP_EVENT:
        return event.get("type") in (TOOL_CALL, TOOL_RESULT)
    return entry.get("type") in (APPROVAL_RESULT, USAGE_RECORD)


def _raw(call_id: str) -> str:
    """A call's id as Kimi's log names it: its ACP id (``<turn>:<id>``) less its turn."""
    return call_id.partition(":")[2] or call_id


async def _logged_in_time(said: Callable[[], Awaitable[bool]], seconds: float) -> bool:
    """Whether Kimi's log ``said`` so within ``seconds``, asked again as it is written: Kimi
    logs an event after it answers for it — a moment after, long after on a busy machine. A
    file of this machine's, read again after a wait that doubles (from :data:`LOG_STEP` to a
    second): some forty reads over the longest wait."""
    step = LOG_STEP
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(seconds):
            while True:
                if await said():
                    return True
                await asyncio.sleep(step)
                step = min(2 * step, 1.0)
    return False


@dataclasses.dataclass(frozen=True, slots=True)
class Ran:
    """A call a background sub-agent ran itself, as its own log tells it (ACP shows none):
    what its run records (``adapters.acp.Deciding.ran``)."""

    #: its id, as ACP names a call (its turn's, then its own)
    ref: str
    name: str
    args: dict[str, Any]
    #: what it returned (Kimi's ``result.output``: its text, or its parts) and whether it failed
    output: Any
    failed: bool
    #: when its start was read (``time.time``)
    started: float
    #: what its permission request was decided with (what Kimi showed its own user of the
    #: call: ``ACPSession.request_permission``), when it asked; ``None``: it asked nothing
    asked: dict[str, Any] | None = None


class Calls:
    """The calls a sub-agent ran itself, as its own log tells them (ACP shows none), each paired
    from its start (:data:`TOOL_CALL`) to its end (:data:`TOOL_RESULT`) — not one whose approval
    was refused (:data:`APPROVAL_RESULT`: Kimi did not run it, as the main agent's run records
    no call it refused), nor a harness tool's, made through the harness's MCP server, whose
    record it is (:meth:`ACPSession.call`)."""

    def __init__(self, shown: LRU[str, tuple[str, dict[str, Any] | None]]) -> None:
        #: what Kimi showed its own user of each call asked about, by its id in its log
        #: (``ACPSession._asked``): what the call was decided with
        self._shown = shown
        #: Kimi's word on the approval of each call the sub-agent asked about (its decision),
        #: by the call's id in its log, until the call's start is read
        self._decided: dict[str, str] = {}
        #: the calls it started and has not ended, by their id in its log
        self._calls: dict[str, tuple[str, str, dict[str, Any], float]] = {}

    def ran(self, entry: Mapping[str, Any]) -> Ran | None:
        """The call a line of the sub-agent's log ends, when it ends one it ran (:class:`Ran`,
        to record); ``None`` for any other line."""
        kind, event = entry.get("type"), entry.get("event") or {}
        raw = str(event.get("toolCallId") or entry.get("toolCallId"))
        name = str(event.get("name") or "")
        if kind == APPROVAL_RESULT:
            self._decided[raw] = str((entry.get("result") or {}).get("decision"))
        elif event.get("type") == TOOL_CALL:
            ran = self._decided.pop(raw, APPROVED) == APPROVED
            if ran and not name.startswith(HARNESS_PREFIX):
                ref, args = f"{event.get('turnId')}:{raw}", dict(event.get("args") or {})
                self._calls[raw] = (ref, name, args, time.time())
        elif event.get("type") == TOOL_RESULT and raw in self._calls:
            ref, name, args, started = self._calls.pop(raw)
            result = event.get("result") or {}
            asked = (self._shown.get(raw) or (None, None))[1]
            failed = bool(result.get("isError"))
            return Ran(ref, name, args, result.get("output"), failed, started, asked)
        return None


class Background(Kept):
    """A Kimi sub-agent at work in the background of a session (``Agent`` with
    ``run_in_background``), and the child run that is its record (``live.Kept``), kept open
    from its call until Kimi's log says its task ended. ACP shows nothing of its work: each
    attempt is served the calls its sub-agent ran, as its own log tells them (:meth:`logged`),
    and waits for the task's end — ``SUCCESS`` with what the sub-agent said last, ``ERROR``
    for a task that failed, ``CANCELLED`` for one stopped in Kimi Code — and ends once Kimi's
    own turn for that end did (``live.SETTLE_SECONDS`` at most): what it said there is the
    run's to tell the chat (:meth:`told`)."""

    stopped_why: ClassVar[str] = STOPPED
    ended_why: ClassVar[str] = ENDED

    def __init__(
        self, session: ACPSession, task_id: str, call_id: str, helper: Any, agent_id: str
    ) -> None:
        super().__init__(session, task_id, call_id, helper)
        self.session: ACPSession = session
        #: its sub-agent's id: whose its requests, its usage and its calls are, in Kimi's log
        self.agent_id = agent_id
        self.calls = Calls(session._asked)

    def logged(self, entry: Mapping[str, Any]) -> None:
        """A line of its sub-agent's own log (ACP shows none of its work): what a model
        request spent (``usage.record``: :meth:`spent`), and each call it ran itself
        (:class:`Calls`), served to the run's attempt to record (:class:`Ran`,
        ``live.Kept.took``). Nothing once its run ended (its task works on, refused whatever it
        asks)."""
        if self.over:
            return
        if entry.get("type") == USAGE_RECORD:
            self.spent(entry)
        elif (ran := self.calls.ran(entry)) is not None:
            self.took(ran)

    def _result(self, runtime: Runtime) -> Any:
        """What an attempt ends with, made of the task's end (the answer: its text)."""
        from acp import text_block
        from acp.schema import AgentMessageChunk

        assert self.ended is not None
        status, summary = self.ended
        if status == TASK_COMPLETED or runtime.budget_spent is not None:
            said = text_block(summary or COMPLETED)
            return AgentMessageChunk(session_update="agent_message_chunk", content=said)
        if status == TASK_KILLED:
            raise RunCancelled(STOPPED)
        raise ACPRunError(summary or FAILED)

    def _charge(self, turn: Turn, *spent: Any) -> None:
        """A model request's usage (a ``usage.record`` of its sub-agent's log) on the attempt
        ``turn``, and on its budget: spent, the run ends there (ACP cannot stop its task)."""
        from trellis.harness import budget

        (record,) = spent
        was = turn.runtime.budget_spent
        accounted(turn.runtime, record, self.session.model)
        if budget.checked(turn.runtime) is not None and was is None:  # it ends once
            self._settled.set()  # it ends now: no turn of Kimi's own is waited for
            self.finished(TASK_KILLED, "")

    def told(self, said: str) -> None:
        """Kimi's own turn for the task's end ended, saying ``said`` (nothing: it was the
        user's turn's answer): what the task spent was read before it (its own log's lines
        come before its end in the main agent's), and the run ends with it."""
        self.replied = said or None
        self._settled.set()

    def waits(self, answer: Any) -> bool:
        """Whether a relayed request was answered that its run pauses on it, so it waits, held,
        for the attempt after the person's answer: a permission request Kimi asked
        (:data:`WAITS`), or a harness tool's call the person must approve (its answer the
        pause's ``WAITING``), which Kimi lets wait as long as its config's MCP tool timeout
        (``adapters.acp.mcp_held``) — the call then runs, approved, and the sub-agent reads its
        result, never the placeholder it would take for the call's failure."""
        return answer is WAITS or (
            bool(getattr(answer, "is_error", False))
            and [getattr(c, "text", None) for c in getattr(answer, "content", None) or []]
            == [WAITING]
        )


class ACPSession(Keeper[Background]):
    """An ACP agent's process for an attempt — kept for its conversation's next turns while
    work in its background goes on (``keeps``) — and what reads its log."""

    lost: ClassVar[str] = LOST
    lost_work: ClassVar[str] = (
        "Kimi Code's session was closed ({why}): the background work under way in it was "
        "stopped: {tasks}"
    )
    code: ClassVar[str] = CODE

    def __init__(
        self,
        key: str,
        shape: Any,
        sessions: LiveSessions,
        *,
        owner: Hashable,
        keeps: bool,
        model: str,
    ) -> None:
        super().__init__(key, sessions, owner=owner)
        #: what the process was started with and has for good (:func:`shape`)
        self.shape = shape
        #: a conversation's: kept past the turn while work in its background goes on
        self.keeps = keeps
        #: the model its usage is counted under
        self.model = model
        self.conn: Any = None
        self.process: Any = None
        #: the harness's MCP server, as ACP hands it to the agent (none: the run has no tool)
        self.servers: list[Any] = []
        #: set once the agent listed that server's tools (``tools.convert.mcp.Served.reached``)
        self.reached: asyncio.Event | None = None
        self.session_id: str | None = None
        #: the session holds what came before (one resumed, loaded or forked: :meth:`opened`)
        self.continued = False
        #: what the session was opened with (its folder, its MCP servers) and what the agent
        #: can do with a session (ACP's ``session_capabilities``): what reopens it
        self._opening: tuple[str, list[Any]] = ("", [])
        self._can: dict[str, Any] = {}
        #: what the harness knows of the agent (``adapters.acp.Profile``)
        self.profile: Any = None
        #: the agent's shell, as the turn that started the process had it (its background
        #: sub-agents' commands are read by it: ``governance.shell``)
        self.shell: Any = None
        #: the main agent's usage, read for each turn (a background sub-agent's is its run's)
        self.usage: Any = None
        #: the agent's log, read for what ACP does not show (:meth:`read`)
        self.log: Any = None
        self.stderr = bytearray()
        self.drain: asyncio.Task[None] | None = None
        #: how many turns of its own Kimi began (for a task's end), as the log says
        self.own_turns = 0
        #: the prompt of the user's latest turn, as the log names it (``turn.prompt``)
        self._prompt: str | None = None
        #: the notifications Kimi steered into that prompt's turn (``prompt.steered``: a task
        #: that ended while it ran): Kimi ends that turn after its step and answers them in a
        #: turn of its own (:meth:`carried_on`)
        self._steered: set[str] = set()
        #: a turn of Kimi's own while it is under way: its id, the task whose end it is for
        #: and whether its notification was steered into the user's turn (:meth:`carried_on`),
        #: and what it said after its last call (its text parts, as the log has them)
        self._carrying: str | None = None
        self._for: tuple[str, bool] = ("", False)
        self._carried: list[str] = []
        #: a turn of Kimi's own ended to go on in another at once (:meth:`_turned`)
        self._goes_on = False
        #: what that turn answered, once it ended, until the turn it carries on takes it
        self._answered: str | None = None
        #: each permission request as Kimi logs it (``interaction.request``), by call id:
        #: whose it is, and what Kimi shows its own user of the call (:func:`_shown`) — the
        #: most recent (``bounded.MAXSIZE``): a request is read here as it is asked
        self._asked: LRU[str, tuple[str, dict[str, Any] | None]] = LRU()
        #: what each sub-agent said last (Kimi's ``subagent.completed``), by its id
        self._said: dict[str, str] = {}
        #: how each task that ended ended, by id (its call's launch may be read after), and
        #: what Kimi's own turn for its end said (nothing: the user's turn's answer)
        self._ended: dict[str, tuple[str, str]] = {}
        self._told: dict[str, str] = {}
        #: the calls a turn of Kimi's own ran, as its log tells them (ACP shows none)
        self._own_calls = Calls(self._asked)
        #: the sub-agents the log says were launched in the background, by the raw id of the
        #: ``Agent`` call each is the task of: its task's id and its own, until the turn
        #: takes them (:meth:`launches`)
        self._launches: dict[str, tuple[str, str]] = {}
        #: what the log says of the work of a sub-agent with no run yet (:func:`_of_its_work`),
        #: by its id: its background run's once the turn took its launch (:meth:`_launched`),
        #: kept while a turn is served, which alone takes a launch (:meth:`read`)
        self._early: dict[str, list[Mapping[str, Any]]] = {}
        #: the sub-agents a call of the turn being served runs in the foreground, by their id
        #: (their spawn's, :meth:`_spawned`): that call's id, and the calls each ran itself
        #: (:meth:`_helping`), while a turn is served
        self._helped: dict[str, tuple[str, Calls]] = {}
        #: the harness tool calls of background sub-agents, by tool: whose each is
        self._calling: dict[str, list[Background]] = {}
        self._stack = contextlib.AsyncExitStack()
        self._tasks: list[asyncio.Task[Any]] = []
        #: the folders its process reads (a home of its turns' set of skills:
        #: ``adapters.acp.RunHome``), let go of when it ends
        self._held: list[Path] = []

    # ------------------------------------------------------------------ its start
    def hold(self, folders: Sequence[Path]) -> None:
        """``folders``, which its process reads, kept while it lives (``skills.held``)."""
        new = [folder for folder in folders if folder not in self._held]
        skills.held(new)
        self._held += new

    async def start(self, spawned: Any, served: Any) -> None:
        """The process (``spawned``: a context of the connection and the process, the agent's
        requests relayed to this session), and the harness's MCP server (``served``: its
        context, each call relayed; ``None``: no tool), started in a context of no run
        (``live.apart``): nothing of the turn that happened to start them stays with them."""

        async def started() -> None:
            if served is not None:
                self.servers = [await self._stack.enter_async_context(served(self))]
            self.conn, self.process = await self._stack.enter_async_context(spawned(self))
            self.drain = asyncio.create_task(self._drained(self.process.stderr))

        try:
            await apart(started())
        except BaseException:
            await self.close()
            raise

    def watch(self, log: Any) -> None:
        """Kimi's log of the session (``adapters.acp.UsageLog``), read from here on as it is
        written; and the process watched, for an end of its own."""
        self.log = log
        log.start()
        work = apart(self._watching())
        self._tasks.append(asyncio.get_running_loop().create_task(work))

    async def _drained(self, stream: asyncio.StreamReader) -> None:
        while chunk := await stream.read(STDERR_TAIL):
            self.stderr.extend(chunk)
            del self.stderr[:-STDERR_TAIL]

    def why_ended(self) -> str:
        tail = self.stderr.decode(errors="replace").strip()
        code = self.process.returncode
        return f"the agent's process ended (exit {code}) in the middle of the turn" + (
            f": {tail}" if tail else ""
        )

    async def answered(self, request: Any) -> Any:
        """The agent's answer to ``request``; when its process ended instead (the connection
        closed with it), why it ended."""
        try:
            return await request
        except Exception as exc:
            raise await self.failed(exc) from exc

    async def failed(self, error: BaseException) -> BaseException:
        """The agent's error — or, when the connection closed (its process ended), why the
        process ended."""
        if not isinstance(error, ConnectionError):
            return error
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(CANCEL_SECONDS):
                await self.process.wait()
                assert self.drain is not None  # started with the process
                await asyncio.shield(self.drain)  # what it said last
        return ACPRunError(self.why_ended())

    async def opened(
        self,
        init: Any,
        cwd: str,
        servers: list[Any],
        runtime: Runtime,
        *,
        fork: bool,
    ) -> str:
        """The session the turn runs in: the one an earlier attempt kept, resumed (else
        loaded) when the agent still holds it — forked (``fork``) when another worker's process
        holds it — else a new one; the journal's: its id."""
        from acp import RequestError

        journal = runtime.replay.journal
        kept = journal.session
        caps = init.agent_capabilities.model_dump() if init.agent_capabilities else {}
        can = self._can = caps.get("session_capabilities") or {}
        self._opening = (cwd, servers)
        if kept is not None:
            try:
                if fork and can.get("fork") is not None:
                    forked = await self.answered(
                        self.conn.fork_session(session_id=kept, cwd=cwd, mcp_servers=servers)
                    )
                    kept = forked.session_id
                else:
                    await self._resumed(kept)
                self.session_id = journal.session = kept
                self.continued = True
                return kept
            except RequestError as exc:
                runtime.events.warning(
                    "acp_session", f"session {kept} was not resumed ({exc}): run again"
                )
                journal.session = None
        created = await self.answered(self.conn.new_session(cwd=cwd, mcp_servers=servers))
        self.session_id = journal.session = created.session_id
        return created.session_id

    async def _resumed(self, kept: str) -> None:
        """The session ``kept`` opened in this process from what the agent keeps of it:
        resumed, else loaded (its history replayed first: no turn is served to take it)."""
        cwd, servers = self._opening
        if self._can.get("resume") is not None:
            opening = self.conn.resume_session(session_id=kept, cwd=cwd, mcp_servers=servers)
        else:
            opening = self.conn.load_session(session_id=kept, cwd=cwd, mcp_servers=servers)
        await self.answered(opening)

    @property
    def reopens(self) -> bool:
        """Whether the session can be reopened in this process (:meth:`reopened`): the agent
        closes a session and resumes one (Kimi's ACP server does)."""
        return self._can.get("close") is not None and self._can.get("resume") is not None

    async def reopened(self) -> None:
        """The session closed in this process and resumed, read again from what the agent
        keeps of it on disk — what Kimi Code's ACP server asks of a client whose prompt it
        refused because another process changed the session's files since this one loaded
        them (its ``session.stale``; Kimi's own CLI does the same, ``reloadOnStale``). A
        resume alone would not do: Kimi passes a session it holds through as it is."""
        assert self.session_id is not None  # a turn's session: opened
        await self.answered(self.conn.close_session(session_id=self.session_id))
        await self._resumed(self.session_id)

    async def asking(self, mode: str | None, log: Any) -> None:
        """The session put in a mode that asks before a call, before its first prompt:
        ``mode`` on a session the run started; else, for an agent whose log says the mode a
        session is in (``UsageLog.asking_in``), that one — its plan mode kept on, a resumed
        session's too — asking, whatever the agent's own configuration started it in (Kimi's
        ``default_permission_mode`` approves on its own behind ACP's ``default``). The log
        must then say so — waited for as a prompt waits for its session
        (``live.SETTLE_SECONDS``: Kimi writes its log after it answers, long after on a busy
        server) — or the run fails (:data:`UNGOVERNED`): no call is governed in a session that
        asks about none. An agent with no such log keeps the mode it starts in."""
        given = mode if not self.continued else None
        wanted, steps = (given, (given,) if given else ()) if log is None else log.asking_in(given)
        for step in steps:
            await self.answered(
                self.conn.set_session_mode(session_id=self.session_id, mode_id=step)
            )
        if log is None:
            return

        async def confirmed() -> bool:
            return log.mode() == (wanted, None)

        # no prompt goes before the log confirms: waited for as long as a prompt waits for
        # its session (``live.SETTLE_SECONDS``), then the run fails
        if not await _logged_in_time(confirmed, live.SETTLE_SECONDS):
            found, alone = log.mode()
            raise ACPRunError(UNGOVERNED.format(wanted=wanted, found=found, alone=alone))

    # ------------------------------------------------------------------ a turn
    async def served(self, attempt: Any, native_input: Any) -> AsyncGenerator[Any, None]:
        """``attempt`` served: its turns' updates and answers (``Attempt.turns``), each request
        of the agent's in the meantime relayed to it. Then the requests it was answering are
        given up, and its calls under way end with it."""
        import contextvars

        turn = Turn(attempt.runtime, attempt, attempt.served, contextvars.copy_context())
        turn.own = attempt.own
        attempt.bind(self)
        self._attach(turn)
        try:
            async with contextlib.aclosing(attempt.turns(native_input)) as items:
                async for item in items:
                    yield item
        finally:
            under_way = list(turn.calls)
            if attempt.served is not None:  # its calls under way: told it ended first
                await attempt.served.stopped()
            await attempt.stopped()
            self.left_own = self.injected and turn.own is not None and not turn.answered
            self._detach(turn)
            if under_way:
                await asyncio.wait(under_way)

    async def busy(self) -> bool:
        """Whether work in its background goes on (the log read first): a task at work, a
        background sub-agent's run not ended, or Kimi's own turn for a task that ended, under
        way or due."""
        await self.read()
        return self.at_work()

    async def queued(self, own: int) -> bool:
        """Whether a prompt answered with no turn of its own was queued behind one of Kimi's
        (:data:`QUEUED`): one is under way now, or began since the prompt was sent (``own``:
        how many had, then) — the log read first. With no log, nothing says so."""
        if self.log is None:
            return False
        await self.read()
        return self.injected or self.own_turns > own

    # ------------------------------------------------------------------ the background
    async def launches(self, calls: Mapping[str, Any]) -> list[str]:
        """The turn's calls (``calls``, by id) whose sub-agent Kimi launched in the background,
        as its log says (``task.started``, with the call it is the task of): ACP tells no end
        of such an ``Agent`` call (Kimi 2.6.2 and 2.8.1 send no update of its result). Each one's
        child run is the task's from here (:meth:`_launched`); their ids."""
        await self.read()
        found = [c for c in calls if _raw(c) in self._launches]
        for call_id in found:
            await self._launched(call_id, *self._launches.pop(_raw(call_id)))
        return found

    async def _launched(self, call_id: str, task_id: str, agent_id: str) -> None:
        """The ``Agent`` call ``call_id`` runs its sub-agent (``agent_id``) in the background,
        as the task ``task_id``: its child run — open since the call started — is kept past
        the turn by this session (:class:`Background`) when it is a conversation's; else it is
        the attempt's, ended by its task's end, or cut off with the attempt
        (``Helpers.settled``, ``Helpers.closed``)."""
        assert self.turn is not None  # the call is the turn's
        helpers = self.turn.runtime.helpers
        helper = helpers.detached(call_id) if self.keeps else None
        # what it did before: its run's — its usage too, which the turn's reads never counted
        # from its spawn on (:meth:`_spawned`: Kimi logs it before its task's start)
        early = self._early.pop(agent_id, [])
        if helper is None:
            helpers.attribute(task_id, call_id, background=True)
        else:
            kept = Background(self, task_id, call_id, helper, agent_id)
            self.background[task_id] = self.sessions.attended[kept.run_id] = kept
            self.usage.skip.add(agent_id)
            for entry in early:
                kept.logged(entry)
        if task_id in self._ended:  # it ended before its launch was read
            await self._task_end(task_id, *self._ended[task_id])
        found = self.background.get(task_id)
        if found is not None and task_id in self._told:  # and Kimi's own turn for it too
            found.told(self._told[task_id])

    async def _task_end(self, task_id: str, status: str, summary: str) -> None:
        """The log says the task ``task_id`` ended: its run (kept, or the turn's helper) ends
        as it did."""
        self._ended[task_id] = (status, summary)
        self._task_ended(task_id, status, summary)
        helpers = self.turn.runtime.helpers if self.turn is not None else None
        if helpers is not None:
            failed = status != TASK_COMPLETED
            said = STOPPED if status == TASK_KILLED else summary
            await helpers.settled(task_id, failed=failed, said=said)

    async def _stop(self, task_id: str) -> None:
        """Nothing: ACP has no way to stop one task (``session/cancel`` stops the main agent's
        turn, not its tasks). It works on, refused whatever it asks, until it ends."""

    # ------------------------------------------------------------------ the log
    async def _watching(self) -> None:
        """The log read as it is written; the session closed once its process ended of
        itself."""
        while self.process.returncode is None:
            await self.read()
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(USAGE_SECONDS):
                    await self.process.wait()
        self.sessions.forget(self, "its process ended")
        self._aside_run(self.close())

    async def read(self) -> None:
        """What the log says since the last read (:meth:`_logged`, a line at a time); then,
        with no turn served, what was kept of a sub-agent with no run goes (only a turn takes a
        launch: :meth:`_launched`), and the session rests or ends as its work stands."""
        if self.log is None:
            return
        for agent, entry in self.log.entries():
            await self._logged(agent, entry)
        if self.turn is None:
            self._early.clear()  # no turn to take a launch: what was kept for one is no run's
            self._helped.clear()
            if not self.closed:
                self._rest()

    async def _logged(self, agent: str, entry: Mapping[str, Any]) -> None:
        """One line of ``agent``'s log: a task started or ended, Kimi's own turns, whose a
        permission request is, what a background sub-agent spent and the calls it ran, its
        run's (``Background.logged``) — the calls of one with no run yet kept for the run the
        turn may make it when it takes its launch (:meth:`_launched`: Kimi writes a sub-agent's
        lines before its launch is read, its log before its task's start even); nothing of an
        agent the harness keeps no run of."""
        kind = entry.get("type")
        info = entry.get("info") or {}
        if kind == "task.started" and info.get("detached"):
            self._task_started(str(info.get("taskId")), str(info.get("description") or "task"))
            if info.get("agentId"):  # a sub-agent's: the ``Agent`` call it is the task of
                launch = (str(info.get("taskId")), str(info.get("agentId")))
                self._launches[str(info.get("parentToolCallId"))] = launch
        elif kind == "subagent.completed":
            self._said[str(entry.get("subagentId"))] = str(entry.get("resultSummary") or "")
        elif kind == "task.terminated":
            summary = self._said.get(str(info.get("agentId")), "") or str(
                info.get("stopReason") or ""
            )
            await self._task_end(str(info.get("taskId")), str(info.get("status")), summary)
        elif kind == "interaction.request":
            self._asked[str(entry.get("toolCallId"))] = (agent, _shown(entry))
        elif kind == SPAWNED:
            await self._spawned(entry)
        elif agent == "main":
            self._turned(kind, entry)
            if self._carrying is not None:
                self._ran_itself(entry)
        else:
            await self._of_sub_agent(agent, entry)

    async def _of_sub_agent(self, agent: str, entry: Mapping[str, Any]) -> None:
        """A line of the sub-agent ``agent``'s own log: its background run's
        (``Background.logged``), the turn's for one a call of the turn runs in the foreground
        (:meth:`_helping`), else kept for the run the turn may make it when it takes its launch
        (``_early``: :meth:`_launched`)."""
        if (found := self._working_as(agent)) is not None:
            found.logged(entry)
        elif agent in self._helped:
            await self._helping(agent, entry)
        elif _of_its_work(entry):
            self._early.setdefault(agent, []).append(entry)

    async def _spawned(self, entry: Mapping[str, Any]) -> None:
        """Kimi spawned a sub-agent (:data:`SPAWNED`) for a call of the turn being served,
        before its first model request. One it runs in the background, of a session that keeps
        its run (:meth:`_launched`), spends for that run alone: from here the turn's reads of
        the log count none of its usage (``UsageLog.skip``), which waits for its run with its
        calls (``_early``) until the turn takes its launch, logged after (Kimi's
        ``task.started`` can come after its first request's usage). One in the foreground
        works for that call: the calls it runs itself are that call's helper's
        (:meth:`_helping`), from those read before its spawn on."""
        agent, parent = str(entry.get("subagentId")), str(entry.get("parentToolCallId"))
        turns = self.turn.options.calls if self.turn is not None else {}
        call_id = next((c for c in turns if _raw(c) == parent), None)
        if call_id is not None and not entry.get("runInBackground"):
            self._helped[agent] = (call_id, Calls(self._asked))
            for early in self._early.pop(agent, []):
                await self._helping(agent, early)
        elif call_id is not None and self.keeps:
            self.usage.skip.add(agent)

    async def _helping(self, agent: str, entry: Mapping[str, Any]) -> None:
        """A line of the log of a sub-agent a call of the turn runs in the foreground: a call
        it ran itself (:class:`Calls`) is recorded by the turn as that call's helper's work
        (``adapters.acp.Attempt.helped``); what it spends is the turn's (its reads of the log
        count it)."""
        call_id, calls = self._helped[agent]
        ran, turn = calls.ran(entry), self.turn
        if ran is not None and turn is not None:
            with contextlib.suppress(Left):
                await turn.within(turn.options.helped(call_id, ran))

    def _working_as(self, agent: str | None) -> Background | None:
        """The background run of the sub-agent ``agent`` (its id in Kimi's log), if it has
        one."""
        return next((b for b in self.background.values() if b.agent_id == agent), None)

    def _ran_itself(self, entry: Mapping[str, Any]) -> None:
        """A line of a turn of Kimi's own: a call it ran itself is told to the run that serves
        the turn (:class:`Ran`), to record."""
        ran = self._own_calls.ran(entry)
        if ran is not None and self.turn is not None and self.turn.own is not None:
            self.turn.queue.put_nowait(ran)

    def _turned(self, kind: Any, entry: Mapping[str, Any]) -> None:
        """A turn of the main agent began or ended: one of Kimi's own (its ``turn.prompt``
        comes from a task's notification, not from the ``user``) is under way until it ends;
        once one ended the session takes a prompt (a task that ended meanwhile was told in it:
        a turn takes what came while it ran). What it says is read (:meth:`_carried_on`): for
        a notification steered into the user's turn (``prompt.steered``), that turn's answer;
        else what it said of its task's end, which that task's run tells the chat
        (:meth:`Background.told`). Another task that ends while it is under way is handed to
        it, and Kimi ends it after its step to go on in a turn that answers for both
        (``turn.ended``'s ``continuation``: ``turn``): they are one, its answer the last's."""
        origin = entry.get("origin") or {}
        if kind == "turn.prompt" and origin.get("kind") == "user":
            if self._goes_on:  # what it went on in is the user's prompt: it ended
                self.injected = False
                self._settled.set()
                self._own_turn_ended()
            self._prompt = str(entry.get("promptId"))
            self._steered.clear()
        elif kind == "turn.prompt":
            self.injected, self.due = True, False
            self.own_turns += 1
            self._settled.clear()
            steered = str(entry.get("promptId")) in self._steered
            self._carrying = str(entry.get("turnId"))
            if self._goes_on:
                steered = steered or self._for[1]
                self._tells(self._for[0], "")  # this one says it, for both
            else:
                self._carried = []
            self._goes_on, self._for = False, (str(origin.get("taskId")), steered)
            if self.turn is None and not steered:  # its calls are a run's of the chat's own
                self.owned()
        elif kind == "prompt.steered" and str(entry.get("activePromptId")) == self._prompt:
            self._steered.update(str(p) for p in entry.get("promptIds") or ())
        elif kind == LOOP_EVENT:
            self._carried_on(entry.get("event") or {})
        elif kind == "turn.ended" and self._continues(entry):
            self._goes_on = True
        elif kind == "turn.ended":
            self.injected = self.due = self.left_own = False
            self._settled.set()
            if str(entry.get("turnId")) == self._carrying:  # never ``None``: none is carried
                self._own_turn_ended()

    def _continues(self, entry: Mapping[str, Any]) -> bool:
        """Whether the turn that ended (``entry``) is one of Kimi's own that goes on in another
        at once — not one its run left (cancelled): what comes then is another's."""
        carrying = str(entry.get("turnId")) == self._carrying and not self.left_own
        return carrying and entry.get("continuation") == "turn"

    def _own_turn_ended(self) -> None:
        """A turn of Kimi's own ended: what it said answers the user's turn its notification
        was steered into (:meth:`carried_on`), or is told by its task's run
        (:meth:`Background.told`, kept by task for a run whose launch is read after)."""
        said, self._carrying, self._goes_on = "".join(self._carried), None, False
        task, steered = self._for
        if steered:  # the user's turn's answer: no turn of the chat's own repeats it
            self._answered, said = said, ""
        turn = self.turn
        if turn is not None and turn.own is not None and not turn.answered:
            turn.answered = True  # the answer of the run that serves it
            turn.queue.put_nowait(said)
            said = ""
        elif self._own_ended(said or None):  # a run of the chat's own tells it
            said = ""
        self._tells(task, said)

    def _tells(self, task: str, said: str) -> None:
        """What Kimi said of ``task``'s end (nothing: another tells it), to its run."""
        self._told[task] = said
        found = self.background.get(task)
        if found is not None:
            found.told(said)

    def _carried_on(self, event: Mapping[str, Any]) -> None:
        """A step of a turn of the main agent's, as its log has it: of a turn of Kimi's own,
        its text after its last call is kept (what Kimi's ``-p`` prints of it)."""
        if self._carrying is None or str(event.get("turnId")) != self._carrying:
            return
        part = event.get("part") or {}
        if event.get("type") == TOOL_CALL:
            self._carried.clear()
        elif event.get("type") == "content.part" and part.get("type") == "text":
            self._carried.append(str(part.get("text") or ""))

    async def carried_on(self) -> str | None:
        """What Kimi answered the user's turn being served with, in a turn of its own: a
        background task that ended while that turn ran has its notification steered into it
        (``prompt.steered``); Kimi then ends the turn after its step, with no answer, and
        answers the notification in a turn of its own right after — which ACP does not
        forward. Its answer, read from the log once it ended (waited for as long as a prompt
        waits for Kimi's own turns, ``live.SETTLE_SECONDS``); ``None`` when nothing was
        steered into the turn, or that turn did not end in time."""

        async def ended() -> bool:
            await self.read()
            return self._answered is not None

        await self.read()
        if not self._steered:
            return None
        await _logged_in_time(ended, live.SETTLE_SECONDS)
        answered, self._answered = self._answered, None
        self._steered.clear()
        return answered

    def _task_ended(self, task_id: str, status: str, summary: str) -> None:
        super()._task_ended(task_id, status, summary)
        if self.due:  # Kimi's own turn for it is to come: no prompt meanwhile
            self._settled.clear()

    async def requested(self, call_id: str) -> tuple[str | None, dict[str, Any] | None]:
        """The permission request ``call_id`` as Kimi's log has it (``interaction.request``:
        its id is the request's less its turn): the agent (its id) whose it is, and what Kimi
        shows its own user of the call — waited for while it is not written yet
        (:data:`ATTRIBUTED_SECONDS`). Neither, when no log says."""
        raw = _raw(call_id)

        async def asked() -> bool:
            await self.read()
            return raw in self._asked

        if self.log is not None:
            await _logged_in_time(asked, ATTRIBUTED_SECONDS)
        return self._asked.get(raw) or (None, None)

    # ------------------------------------------------------------------ the agent's requests
    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        """An update: the turn's, when one is served (Kimi sends none of another's)."""
        if self.turn is not None:
            await self.turn.options.session_update(session_id, update, **kwargs)

    async def request_permission(
        self, options: list[Any], session_id: str, tool_call: Any, **kwargs: Any
    ) -> Any:
        """A call the agent asks permission for, decided by whoever answers for it
        (:meth:`_relayed`); with nobody, refused (``live.UNATTENDED``). A call the turn saw no
        update of (a sub-agent's: ACP shows none, and Kimi's request carries no arguments) is
        decided with what Kimi shows its own user of it, as its arguments."""
        name = tool_call.title or ""
        found, shown = await self._asker(tool_call.tool_call_id)
        if shown is not None and tool_call.raw_input is None:
            tool_call = tool_call.model_copy(update={"raw_input": shown})
        if found is not None and name.startswith(HARNESS_PREFIX):  # its harness tool's call
            self._calling.setdefault(name.removeprefix(HARNESS_PREFIX), []).append(found)
        if found is None and self.injected and self._main(tool_call.tool_call_id):
            await self.answering()  # a call of Kimi's own turn: its run's
        answer = await self._relayed(
            found, lambda to: to.request_permission(options, session_id, tool_call)
        )
        if answer is not OVER:
            return answer
        self.refused[name] += 1
        return chosen(options, "reject_once")

    async def create_elicitation(self, message: str, mode: Any, **kwargs: Any) -> Any:
        """A form the agent asks its user to fill (Kimi's ``AskUserQuestion``: the main
        agent's — its sub-agents have no such tool), asked by the turn being served; with
        none, left unfilled."""
        answer = await self._relayed(None, lambda to: to.create_elicitation(message, mode))
        return unfilled() if answer is OVER else answer

    async def _asker(self, call_id: str) -> tuple[Background | None, dict[str, Any] | None]:
        """Whose request the one for the call ``call_id`` is — a background sub-agent's run,
        else ``None``: the main agent's, or a sub-agent's of the turn — and what Kimi shows
        its own user of that call (:meth:`requested`; nothing is read for a call the turn
        saw: its own)."""
        turn = self.turn
        main = turn is not None and call_id in turn.options.calls
        agent, shown = (None, None) if main else await self.requested(call_id)
        if agent is not None and turn is not None:
            # a sub-agent just launched may ask before the turn took its launch: taken now
            with contextlib.suppress(Left):
                await turn.within(turn.options.launched())
        return self._working_as(agent), shown

    def _main(self, call_id: str) -> bool:
        """Whether Kimi's log says the call ``call_id`` asked about is the main agent's."""
        return (self._asked.get(_raw(call_id)) or (None, None))[0] == "main"

    async def _relayed(
        self, found: Background | None, asked: Callable[[Any], Coroutine[Any, Any, Any]]
    ) -> Any:
        """A request of the agent's (``asked``: made of the ACP client that answers it) to
        whoever answers for it: a background sub-agent's by its run's attempt
        (``adapters.acp.Deciding``), turn or no turn; any other by the turn being served
        (its ``adapters.acp.Attempt``). ``OVER`` with nothing to answer it — no turn, a
        background run that ended."""
        turn = self.turn  # the turn being served once whose request it is was read
        if found is not None:

            async def decided(at: Turn) -> Any:
                return await asked(at.options)

            return await found.asked(decided)
        if turn is not None:
            with contextlib.suppress(Left):
                return await turn.within(asked(turn.options))
        return OVER

    async def call(self, name: str, args: dict[str, Any]) -> Any:
        """A harness tool's call (the MCP server's): a background sub-agent's (its permission
        request said so) made in its run's attempt; else the turn being served's; with neither,
        refused."""
        from trellis.harness.tools.convert import mcp

        waiting = self._calling.get(name)
        found = waiting.pop(0) if waiting else None
        if found is not None:

            async def made(at: Turn) -> Any:
                return await at.tools.called(name, args)

            answer = await found.asked(made)
            if answer is not OVER:
                return answer
        turn = self.turn if found is None else None
        if turn is not None:  # it lists what the process lists (its shape): it has the tool
            with contextlib.suppress(Left):
                return await turn.within(turn.tools.called(name, args))
        self.refused[name] += 1
        return mcp.refused(UNATTENDED)

    # the agent's files and terminals: a sandboxed run's, whose process is never kept — its
    # turn's attempt answers them (``adapters.acp.Sandboxed``)
    def _boxing(self) -> Any:
        assert self.turn is not None  # the requests of a sandboxed run's own turn
        return self.turn.options

    async def read_text_file(self, **kwargs: Any) -> Any:
        return await self._boxing().read_text_file(**kwargs)

    async def write_text_file(self, **kwargs: Any) -> Any:
        return await self._boxing().write_text_file(**kwargs)

    async def create_terminal(self, **kwargs: Any) -> Any:
        return await self._boxing().create_terminal(**kwargs)

    async def terminal_output(self, **kwargs: Any) -> Any:
        return await self._boxing().terminal_output(**kwargs)

    async def wait_for_terminal_exit(self, **kwargs: Any) -> Any:
        return await self._boxing().wait_for_terminal_exit(**kwargs)

    async def kill_terminal(self, **kwargs: Any) -> Any:
        return await self._boxing().kill_terminal(**kwargs)

    async def release_terminal(self, **kwargs: Any) -> Any:
        return await self._boxing().release_terminal(**kwargs)

    # ------------------------------------------------------------------ its end
    def _closing(self) -> None:
        """Nothing waits on the session itself: a turn's own queue is its attempt's."""

    async def _disconnect(self) -> None:
        """The log's reader stopped, the harness's MCP server and the process ended (the
        SDK's own shutdown: a process already gone is no error)."""
        for task in self._tasks:  # the log's reader (the stderr's ends with the process)
            task.cancel()
        try:
            await self._stack.aclose()
        finally:
            held, self._held = self._held, []
            skills.removed(held)  # nothing reads them here any more

    async def released(self) -> None:
        """The conversation let go of the session for good: its next turn is not sent to
        continue it (``Agent.sessions``) — at once, so a turn that comes while it closes takes
        its earlier turns from the harness, as a turn on a server that kept no session does —
        and once the process ended, the session's own files leave the agent's home
        (``UsageLog.removed``: its user's Kimi home keeps its login and its config), whatever
        closing meets."""
        assert self.kept_in is not None  # a session is kept once it served a turn
        kept = self.kept_in.get(self.key)
        if kept is not None and kept.session == self.session_id:
            self.kept_in.pop(self.key)
        try:
            await self.close()
        finally:  # a kept session's agent keeps a log (``adapters.acp._follows``)
            self.log.removed()


def shape(target: Any, env: Mapping[str, str], tools: Any, headers: str) -> tuple[str, str]:
    """What a process started for ``target`` with ``env`` and the harness's ``tools`` has for
    good, which a later turn must bring the same to be served by it: its settings (its
    command, its working directory, its environment less what each turn brings of its own —
    its run's gateway headers: ``headers`` —, its own MCP servers, its mode, its model), and
    the harness tools its server lists with their schemas."""
    listed = [] if tools is None else tools.listed
    kept = {k: v for k, v in env.items() if k != headers}
    fixed = [target.command, target.cwd, kept, target.mcp_servers, target.mode, target.model]
    return json.dumps(fixed, sort_keys=True, default=str), json.dumps(listed, default=str)


__all__ = ["CODE", "GONE", "GONE_SAID", "LOST", "QUEUED", "ACPSession", "Background", "shape"]
