"""Sandboxes: ``sandbox()``, a place where the model runs commands and changes files away from
the host — one entry, given where each engine takes it:

    ReAct("You analyse data.", model, backend=sandbox())        # ReAct: its backend
    create_deep_agent(model, **sandbox().deep_agent())          # Deep Agents: backend=
    await agent.tools.use(sandbox().tools())                    # a function, a LangGraph graph

As a backend (``ReAct``, Deep Agents: ``trellis.harness.sandbox.backend``) Deep Agents' file
tools and its ``execute`` work in the run's sandbox. As tools (:meth:`SandboxSource.tools`) the
model gets three harness tools: :data:`EXEC` (a shell command: its exit code, stdout and
stderr), :data:`READ` (a file, as text) and :data:`WRITE` (a file). Each call goes through the
bridge like any tool's — a failed command's result adds a ``hint`` when the sandbox knows why
(:func:`~trellis.harness.sandbox.base.hint`: the memory limit it went past, a module it cannot
install) — governed (``sandbox_exec`` and ``sandbox_write`` write,
``sandbox_read`` reads; the catalog may say more), journaled (a resumed run reads the same
output and runs nothing again), recorded and redacted, and bounded by its ``call_timeout`` — a
command out of time is killed, and its effect is unknown to the model, as any write's.

The sandbox lives as long as its run, with nothing to call:

* **made** at the run's first sandbox call (once, however many calls come at once), named and
  labelled after the run (:func:`ref_of`): ``create`` adopts a sandbox of that name, so the
  attempt after a crash works in the one its predecessor made;
* **recorded** in the run's journal, and saved as its progress, as soon as it exists — before
  any call uses it. Every later attempt (after a pause, after a crash, on another worker)
  **attaches** to it and never replaces it blindly: one that is gone is made again from the
  snapshot taken when the run last paused, if no call has changed it since; otherwise every
  call is refused, saying the sandbox is lost (:class:`SandboxLost`);
* **snapshotted, then paused**, as far as its provider can, when the run pauses for a person
  (:func:`paused`);
* **deleted** when the run ends, whichever way (:func:`ended`) — except a queued run that failed
  with an error agent-runs runs it again after, whose next attempt goes on in it. A sandbox
  whose run ended without deleting it (its process died; agent-runs ended it) is deleted by
  :func:`reap`, which runs in the background when a process makes a sandbox for a tenant (at
  most every :data:`REAP_SECONDS`).

The provider is the one given (``sandbox(provider)``), else :func:`default_provider`'s: the
tenant's shared Docker container (of ``sandbox(image=)``) when the daemon ``DOCKER_HOST`` names
answers; else the isolation layer the deployment installed (``host.install``); else the run's
own folder on this machine, with no isolation, as the harness's own shell, said once in the log.

**A shell by default**: an agent the harness wraps gets one with nothing to write
(:func:`code_for`, at ``h.wrap``), as Claude Code and Kimi Code have their own — ``ReAct`` as
Deep Agents' ``execute`` on its backend (``backend.CodeBackend``), every other agent as
``sandbox_exec`` (:data:`CODE`: one tool, a few words) — in a working folder of the run's own on
this machine, with no isolation (:func:`default_sandbox`: ``local.LocalFolders``; ``sandbox()``
given to the agent is isolated where a Docker daemon answers). The folder is made at the run's
first command, as any sandbox. None is given ``without=["code"]`` (the agent's own switch),
where the deployment says ``TRELLIS_HOST_EXECUTION=deny``, or to an agent that brings its own
(``Adapter.code``: Claude Code's and Kimi Code's shells, Deep Agents' or LangChain's or
OpenAI's own shell, a sandbox backend, ``sandbox()`` among its tools).
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import functools
import hashlib
import itertools
import json
import logging
import math
import os
import posixpath
import re
import shlex
import shutil
import socket
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from trellis.contracts import (
    ConfigurationError,
    ErrorCategory,
    HarnessError,
    ToolError,
    ToolSpec,
    stable_id,
)
from trellis.harness import host
from trellis.harness.bounded import LRU, Attached
from trellis.harness.files import file_name, unfollowed
from trellis.harness.runtime import Runtime, current
from trellis.harness.sandbox.base import (
    AGENT,
    FILES_PATH,
    IDLE_DAYS,
    OUTPUTS,
    OUTPUTS_PATH,
    RUN,
    SKILLS_PATH,
    TENANT,
    TOUCHED,
    ExecResult,
    Sandbox,
    SandboxLost,
    SandboxProvider,
    SandboxRef,
    SandboxSpec,
    SupportsPause,
    SupportsSnapshot,
    audited,
    hint,
    in_workdir,
    made_runnable,
    runnable,
)
from trellis.harness.sandbox.docker import DockerSandbox, docker_host
from trellis.harness.sandbox.isolation import (
    RESULTS_PATH,
    HostSandbox,
    Limits,
    isolated_end,
    isolated_run,
    layer_of,
    name_of,
)
from trellis.harness.sandbox.shared import SharedDockerSandbox
from trellis.harness.tools import query
from trellis.harness.tools.base import READ_RETRIES, REMOTE_TIMEOUT_SECONDS, Tool, retried

if TYPE_CHECKING:
    from trellis.harness.adapters.base import Left
    from trellis.harness.agent import Agent
    from trellis.harness.runs import RunStore

log = logging.getLogger("trellis.sandbox")

#: The tools.
EXEC: Final = "sandbox_exec"
READ: Final = "sandbox_read"
WRITE: Final = "sandbox_write"
#: The ``CUSTOM`` event a run's sandbox is reported with (``created``, ``attached``,
#: ``restored``, ``paused``), and the code of its warnings.
EVENT: Final = "sandbox"
#: The most of a file ``sandbox_read`` returns: a larger one is read in parts with a command.
READ_BYTES: Final = 256 * 1024
#: The longest sandbox name (the strictest provider's); a longer one is the run id's digest.
NAME_CHARS: Final = 63
#: How often a process deletes, in the background, a tenant's sandboxes whose runs ended
#: without deleting them (the first time it makes one, then at most this often).
REAP_SECONDS: Final = 600.0
#: When this process began to delete each sandbox (the most recent; :data:`_STEPS`): a run's
#: end and the reaper, which may come to one sandbox at once, delete it once.
_DELETING: LRU[tuple[str, str], int] = LRU()
_STEPS = itertools.count()


def _claimed(ref: SandboxRef, *, since: int | None = None) -> bool:
    """Whether this caller is the one to delete ``ref`` (and it is marked so, with no
    ``await`` between the look and the mark): a run's end (``since`` ``None``), unless the
    reaper began to — a run's sandbox is made once and ended once; the reaper, unless
    someone began to since its round began (``since``: its listing may be older than that
    delete; a sandbox deleted before it and made again since is its to delete)."""
    key = (ref.provider, ref.id)
    begun = _DELETING.get(key)
    if begun is not None and (since is None or begun >= since):
        return False
    _DELETING[key] = next(_STEPS)
    return True


#: What the environment card is read with, in a sandbox made for it alone: the Python version,
#: then each installed distribution as ``name==version`` (the standard library's
#: ``importlib.metadata``; pip's own tools left out).
PROBE: Final = (
    'python3 -c "import sys, importlib.metadata as m; '
    "print(sys.version.split()[0]); "
    "print(' '.join(sorted({d.metadata['Name'].lower() + '==' + d.version "
    "for d in m.distributions() if d.metadata['Name'] "
    "and d.metadata['Name'].lower() not in ('pip', 'setuptools', 'wheel')})))\""
)
#: The most a probe may take, in seconds (its sandbox made, the script run).
PROBE_SECONDS: Final = 60.0
#: The most a ``sandbox()`` given no provider waits for the Docker daemon's answer.
PING_SECONDS: Final = 1.0
#: The most distributions the card names; the rest are counted.
CARD_PACKAGES: Final = 80
#: The label of a sandbox made only to read the environment card.
PROBE_LABEL: Final = "trellis.probe"
#: Each output file's size and its path below the folder, one per line, at any depth (hidden
#: folders left out; POSIX sh: any image's shell): a file in a folder inside it is the user's
#: too (:func:`given_name`).
LIST_OUTPUTS: Final = (
    f'find -H {OUTPUTS} -type d -name ".?*" -prune -o ! -type d -print 2>/dev/null | '
    'while IFS= read -r f; do [ -f "$f" ] && '
    f'printf "%s %s\\n" "$(wc -c < "$f")" "${{f#{OUTPUTS}/}}"; done; true'
)
#: The size of the file at ``path``, nothing when it is no file (POSIX sh).
SIZE_OF: Final = 'f={path}; [ -f "$f" ] && wc -c < "$f"; true'
#: The most files of the working directory one look lists (a tree of dependencies is cut off
#: here: what is new past it is not named).
LISTED_MOST: Final = 5_000
#: The working directory, each output file's size and name, an empty line, then the path of
#: each file (or link) under the working directory, at any depth, that is not in the kept folder
#: (hidden folders left out): what the model's command or file is told with its result is
#: read from this (:meth:`SandboxSource.outputs_said`). Only the files directly in the
#: working directory were listed, so one a command wrote a folder down — ``reports/`` — was
#: neither said to be the user's nor not.
OUTPUTS_NOW: Final = (
    f'printf "%s\\n" "$PWD"; {LIST_OUTPUTS}; printf "\\n"; '
    'find . -type d -name ".?*" -prune -o ! -type d '
    f'! -path "./{OUTPUTS}/*" -print 2>/dev/null '
    f'| sed "s|^\\./||" | head -n {LISTED_MOST}; true'
)
#: The size of each of ``{paths}`` (each a sh word) in the working directory, by its place among
#: them, one a line: ``link`` for a link, nothing for one that is no file (POSIX ``sh``).
SIZES_OF: Final = (
    'n=0; for f in {paths}; do if [ -L "$f" ]; then echo "$n link"; '
    'elif [ -f "$f" ]; then echo "$n $(($(wc -c < "$f")))"; fi; n=$((n + 1)); done; true'
)
#: What a command or a file that names :data:`OUTPUTS` is told: the files the user gets so
#: far, or that there is none yet — with the folder's whole path, the one place a file for
#: the user is written.
OUTPUTS_HOLD: Final = "In {folder}/ for the user: {files}."
OUTPUTS_EMPTY: Final = "No file is in {folder}/ yet: write the user's files there."
#: What a command that left a new file in the folder it works in, but not in that one, is told,
#: once per file; and a file written there by its path: given only when the answer names it
#: (:func:`delivered`).
OUTPUTS_BESIDE: Final = (
    "Not in {folder}/, so given to the user only if your answer names it: {files}."
)
#: What one that left a file outside the folder it works in is told: never given.
OUTPUTS_OUTSIDE: Final = "Not in {folder}/, so not given to the user: {files}."
#: What the run's end warns of the files it wrote that its answer names and that are not given
#: (:func:`delivered`): outside the folder it works in, or not known to be its own.
LEFT_OUT: Final = f"Written outside {OUTPUTS}/, so not given to the user: {{files}}."
#: The most new files beside the folder named at once; the rest are counted.
BESIDE_NAMED: Final = 20
#: A path a command's text names outside its working directory, as written: from the root or
#: from the home folder (``/tmp/report.html``, ``~/reports/q3.html``), a word or the end of
#: one (``>/tmp/a``, ``of=/tmp/a``), never inside another (``a/b``, ``http://x/y``).
NAMED_OUTSIDE: Final = re.compile(
    r"(?:^|[\s'\"=>(:,])((?:~/|/)[^\s'\"<>|;&()`$\\,*?]*[^\s'\"<>|;&()`$\\,*?/.])"
)
#: Which of the paths a command named outside its working directory (``{paths}``: each a sh
#: word) is a file changed in the last ``{minutes}`` minutes — one the command may have
#: written: its place among them, one a line (POSIX ``sh`` and ``find``). Nothing else
#: outside the working directory is looked at.
CHANGED_OUTSIDE: Final = (
    "n=0; for f in {paths}; do "
    '[ -n "$(find "$f" -maxdepth 0 -type f -mmin -{minutes} 2>/dev/null)" ] && echo "$n"; '
    "n=$((n + 1)); done; true"
)
#: The roots a provider maps into the run's own folder (its kept folder, skills, files and
#: kept results): never outside it.
MAPPED: Final = (OUTPUTS_PATH, SKILLS_PATH, FILES_PATH, RESULTS_PATH)
#: The largest output file kept; a larger one is left, said in a warning (and to the model, as
#: it is left: :data:`OUTPUTS_OVER`).
OUTPUT_MAX_BYTES: Final = 50 * 1024 * 1024
#: What a file directly in that folder past the size kept is told, once: not the user's, and why.
OUTPUTS_OVER: Final = (
    f"Past the {OUTPUT_MAX_BYTES // 2**20} MiB a file may be, so not given to the user: {{files}}."
)
#: The one rule of which files the user is given (:func:`delivered`), naming no tool: every
#: text that says where the user's files go — on every adapter, whichever tool writes them —
#: is this, or starts from it.
GIVEN: Final = (
    f"Files you write directly in {OUTPUTS}/ of your working folder are given to the user."
)
#: How long a run's own working folder lasts: made at its first command, deleted as the run
#: ends (:func:`ended`) — the conversation's next turn is another run, in another folder. (A
#: CLI's folder is its conversation's: :func:`conversation_folder`.)
LASTS: Final = "The folder is deleted when this turn ends."
#: What a run is told of the folder its commands work in, with no tool named: where each
#: command starts and :data:`GIVEN` — what is true of every folder a run works in, however long
#: it lasts (an OpenAI Agents ``SandboxAgent``'s session its app keeps outlives the run).
WORKS_IN: Final = f"Commands start in your working folder. {GIVEN}"
#: What a run whose working folder is its own is told of it: :data:`WORKS_IN` and
#: :data:`LASTS` — once, after its instructions (:func:`worked_in`), never in a tool's
#: description (a fitted window cuts one to its first sentence), whichever shell runs its
#: commands there. Every sandbox the harness makes for a run (``SandboxSource``: the run's
#: folder, Docker, the shared container, a provider of yours) is deleted as the run ends
#: (:func:`ended`).
DELIVERED: Final = f"{WORKS_IN} {LASTS}"
#: What the command tool's description says it names with a command's result.
DELIVERS: Final = f"A file a command leaves outside {OUTPUTS}/ is named with its result."
#: What the command tool's description says of the run's data, naming no tool the run may not
#: be offered yet (``query_result`` is, once a result is kept: its note says how to use it).
STARTS: Final = "A result this run saved is a file here, at the path its note names."
#: What an agent working in a folder of its own on this machine (Claude Code's, Kimi Code's:
#: ``Adapter.workdir``) is told with its context: the same ``outputs/``, kept the same way —
#: for a file meant for the user that they named no place for; one they placed goes where
#: they said (its own ``Write`` as the SDK does it without the harness). A file its file
#: tools write by a bare name in that folder is kept for the user too, as a copy
#: (``Runtime.wrote_file``): nothing it need be told to do, so its words are as they were.
DELIVERS_HERE: Final = (
    f"{GIVEN} Write a file the user names, or gives a path or folder for, exactly there (a bare "
    f"name is in your working folder); use {OUTPUTS}/ for a file you make to give the user "
    "that they named no place for."
)


#: What the shell the harness gives an agent by itself says (:func:`code_for`:
#: ``sandbox_exec``, ``ReAct``'s ``execute``): what the model needs, in as few words as the
#: other tools take — a kept result's note names its file there (``tools.results.CODE``), and a
#: failed command's result says what went wrong (``base.hint``) — with the sandbox's own
#: ``call_timeout`` (``SandboxSource.code_said``).
CODE: Final = (
    "Run a shell command (sh -c; python3 too; stopped after {timeout:g} s): its exit code and "
    "output."
)
#: What the harness's own ``sandbox_exec`` answers in a run whose agent it did not give it
#: (:func:`gives_exec`) and that has no sandbox of its own to run it in: one bound by hand
#: (``h.harness_tools()``) to an agent whose framework has a shell of its own, or to one its
#: framework allows none (Deep Agents beside file permissions).
NOT_GIVEN: Final = (
    f"{EXEC} is not this agent's: it runs commands with its framework's own shell (Deep Agents' "
    "execute, its sandbox's tools), or has none (its framework allows none)"
)
#: The sandbox the harness gives an agent by itself, once made (:func:`default_sandbox`;
#: ``None``: none, as the test suite's agents have it).
_DEFAULT: dict[str, SandboxSource | None] = {}


class SandboxSource:
    """A sandbox of the run's own (what :func:`sandbox` returns), given where each engine takes
    it: ``ReAct(backend=...)`` as it is, :meth:`deep_agent` for a ``create_deep_agent`` of your
    own, :meth:`tools` for an engine with no sandbox of its own (a function, a LangGraph
    graph). Every way works in the same per-run sandbox."""

    #: which of the run's sandboxes it reads (``Journal.held``): the harness's
    place = EVENT

    def __init__(self, provider: SandboxProvider | None, spec: SandboxSpec, timeout: float) -> None:
        self.provider = provider
        self.spec = spec
        #: the most one call (a command) may take, in seconds
        self.call_timeout = timeout
        #: what the shell the harness gives an agent by itself says (:data:`CODE`): its
        #: ``sandbox_exec``, and Deep Agents' ``execute`` on it (``backend.CodeCard``)
        self.code_said = CODE.format(timeout=timeout)
        path = {"path": "the file's path"}
        self._tools = [
            Tool(
                _spec(
                    EXEC,
                    "Run a shell command in your sandbox (sh -c, in its working directory): "
                    f"its exit code, stdout and stderr. {DELIVERS} {STARTS}",
                    {"command": "the command"},
                    side_effects="write",
                ),
                self._exec,
                timeout=timeout,
                confined=True,
            ),
            Tool(
                _spec(
                    READ,
                    f"Read a text file of your sandbox, at most {READ_BYTES // 1024} KiB.",
                    path,
                    side_effects="read",
                ),
                self._read,
                timeout=timeout,
            ),
            Tool(
                _spec(
                    WRITE,
                    "Write a text file in your sandbox (its directories are made).",
                    {**path, "content": "what the file holds"},
                    side_effects="write",
                    idempotent=True,  # the same content at the same path has one effect
                ),
                self._write,
                timeout=timeout,
                confined=True,
            ),
        ]
        self._as_tools = SandboxTools(self)
        #: the shell the harness gives an agent by itself (:func:`code_for`): the command
        #: alone, in a few words, off in a run ``without=["code"]``
        self._code = Tool(
            _spec(EXEC, self.code_said, {"command": "the command"}, side_effects="write"),
            self._given_exec,
            feature="code",
            timeout=timeout,
            confined=True,
        )
        self._as_code = SandboxTools(self, default=True)
        #: when this process last reaped each tenant's sandboxes (``time.monotonic``)
        self._reaped: LRU[str, float] = LRU()
        #: the kept results each attempt has written into its sandbox (:meth:`with_results`)
        self._written: weakref.WeakKeyDictionary[Runtime, set[str]] = weakref.WeakKeyDictionary()
        #: the kept files each attempt has written into its sandbox (:meth:`with_files`)
        self._files: weakref.WeakKeyDictionary[Runtime, set[str]] = weakref.WeakKeyDictionary()
        #: the skills each attempt has written into its sandbox (:meth:`with_skills`)
        self._skills: weakref.WeakKeyDictionary[Runtime, set[str]] = weakref.WeakKeyDictionary()
        #: each attempt's working directory and the files seen directly in it (:meth:`seen`)
        self._beside: weakref.WeakKeyDictionary[Runtime, tuple[str, set[str]]] = (
            weakref.WeakKeyDictionary()
        )
        #: the environment card, once read (:meth:`card`); ``""`` when none could be
        self._card: str | None = None
        self._probing = asyncio.Lock()

    async def card(self) -> str:
        """What the sandbox's image holds, for the model to write code that runs there the
        first time: its Python version and installed distributions, and — with no network —
        that nothing else can be installed. Read once per process, in a sandbox made for it
        alone and deleted at once; ``""`` when it cannot be read (no daemon: said once in the
        log; an image without Python: said in the card)."""
        if _host_denied(self.provider_for(), current()):
            return ""  # no command on this machine: the deployment switched them off
        async with self._probing:
            if self._card is None:
                self._card = await self._probed()
            return self._card

    async def _probed(self) -> str:
        provider = self.provider_for()
        ref = SandboxRef(
            provider=provider.name,
            id=f"trellis-probe-{uuid.uuid4().hex[:16]}",
            labels={PROBE_LABEL: "1"},
        )
        try:
            async with asyncio.timeout(PROBE_SECONDS):
                box = await provider.create(ref, self.spec.model_copy(update={"files": {}}))
                try:
                    found = await box.exec(PROBE, timeout=PROBE_SECONDS)
                finally:
                    await provider.delete(ref)
        except Exception as exc:
            log.warning("the sandbox's environment card was not read: %s", exc)
            return ""
        return card_of(found, offline=self.offline)

    def tools(self) -> SandboxTools:
        """The sandbox as three harness tools (:data:`EXEC`, :data:`READ`, :data:`WRITE`), a
        tool source: ``agent.tools.use(sandbox().tools())``, for an engine with no sandbox of
        its own. The same object every time."""
        return self._as_tools

    def code(self) -> SandboxTools:
        """The code tool the harness gives an agent by itself, a tool source: ``sandbox_exec``
        (:data:`CODE`), with no environment card — nothing is made until a run calls it."""
        return self._as_code

    def deep_agent(self) -> dict[str, Any]:
        """``create_deep_agent``'s arguments for this sandbox: its ``backend`` (Deep Agents'
        ``BaseSandbox`` on the run's sandbox: its file tools and ``execute`` work in it) —
        ``create_deep_agent(model, **sandbox().deep_agent())``."""
        from trellis.harness.sandbox.backend import SandboxBackend  # noqa: PLC0415 - Deep Agents

        return {"backend": SandboxBackend(self, call_timeout=self.call_timeout)}

    @property
    def offline(self) -> bool:
        """Whether the model is told the sandbox has no network: its spec says none, and its
        provider confines it — the run's own folder on this machine (``local.LocalFolders``,
        what a ``sandbox()`` given no provider falls back to) confines nothing."""
        from trellis.harness.sandbox.local import LocalFolders  # noqa: PLC0415 - it imports us

        return self.spec.network == "none" and not isinstance(self.provider_for(), LocalFolders)

    def provider_for(self) -> SandboxProvider:
        """The provider given, else :func:`default_provider`'s: the tenant's shared container
        on Docker when its daemon answers, else the isolation layer the deployment installed,
        else the run's own folder on this machine. Chosen once."""
        if self.provider is None:
            self.provider = default_provider(self.spec.image)
        return self.provider

    async def opened(self, runtime: Runtime, *, changes: bool = False) -> Sandbox:
        """The run's sandbox: the one this attempt attached, else the one the journal names,
        else a new one. ``changes``: the call changes the sandbox, so the snapshot of the run's
        last pause no longer makes it again (forgotten, and saved so, before the call)."""
        journal = runtime.replay.journal
        async with runtime.replay.exclusive(EVENT):
            if runtime.sandbox is None:
                runtime.sandbox = await self._opened(runtime)
            # one sandbox a run: another provider's tools never work in the one it has
            _same_provider(runtime.sandbox.ref, self.provider_for())
            if changes and journal.sandbox is not None and journal.sandbox.pop("snapshot", None):
                await runtime.progress(now=True)
            if changes:  # what it held before the run's first write there is not the run's
                await self.seen(runtime, runtime.sandbox)
            return runtime.sandbox

    async def _opened(self, runtime: Runtime) -> Sandbox:
        provider = self.provider_for()
        if _host_denied(provider, runtime):
            raise ConfigurationError(HOST_DENIED)
        journal = runtime.replay.journal
        if journal.sandbox is None:
            await self._reaping(provider, runtime)
            box = await provider.create(ref_of(runtime, provider.name), self.spec)
            journal.sandbox = _recorded(box.ref)
            await runtime.progress(now=True)  # named before any call uses it
            runtime.events.custom(EVENT, action="created", sandbox=box.ref.id)
            return box
        ref = SandboxRef.model_validate(journal.sandbox)
        _same_provider(ref, provider)
        try:
            box, action = await provider.attach(ref), "attached"
        except SandboxLost:
            if ref.snapshot is None:
                raise
            box, action = await provider.create(ref, self.spec), "restored"
        runtime.events.custom(EVENT, action=action, sandbox=ref.id)
        return box

    async def with_results(self, runtime: Runtime, box: Sandbox) -> None:
        """The results the run keeps (``tools.results``: a large one, or one cut to fit the
        window; its conversation's earlier turns' too, ``tools.query.saved``) written into its
        sandbox at the path the model was given, before a command runs or a file is read
        there — so code counts, sums, filters and ranks every row of one, instead of the model
        paging it into its context. Each once per attempt (a later attempt's sandbox may be one
        made again from a snapshot)."""
        written = self._written.setdefault(runtime, set())
        await query.load(runtime)  # those its conversation's earlier turns kept, by reference
        kept = query.saved(runtime)
        for path in [p for p in kept if p not in written]:
            await box.write(path, kept[path].encode())
            written.add(path)

    async def with_files(self, runtime: Runtime, box: Sandbox) -> None:
        """The files its conversation's earlier runs kept for the user that the run was told of
        (``tools.stored.placed``: this user's, in this chat), written into its sandbox, as copies,
        at the path it was told (``/files/<run>/<name>``: :data:`.base.FILES_PATH`) before a
        command runs or a file is read there — so its code opens an earlier turn's chart or
        workbook as it is, and writes a changed copy in ``outputs/``, a new file. Each fetched
        from the file store once per attempt, only when a command or a read runs (a run that
        runs none fetches nothing); within the sandbox's disk budget's share
        (``tools.query.PLACED_SHARE``: one past it is left, said in the log); one the store
        does not give is left (said in the log). Removed with the sandbox, as its run ends."""
        files = query.placed_files(runtime)
        written = self._files.setdefault(runtime, set())
        limits = getattr(box, "limits", None)
        room = None if limits is None else limits.workspace_mib * 1024 * 1024 // query.PLACED_SHARE
        for path, folder, name in [f for f in files if f[0] not in written]:
            written.add(path)
            data = await query.fetched(runtime, folder, name)
            if data is None:
                continue
            if room is not None and len(data) > room:
                log.warning(
                    "run %s: the kept file %s is past the disk's share", runtime.run_id, name
                )
                continue
            room = None if room is None else room - len(data)
            await box.write(path, data)

    async def with_skills(self, runtime: Runtime, box: Sandbox, named: str = "") -> None:
        """The run's skills its model read (:func:`read_skill`: ``load_skill``, Deep Agents'
        ``read_file`` of one's file) or ``named`` (a command, a path) names in their folder,
        written into its sandbox at :data:`.base.SKILLS_PATH` ``/<name>/``, each file where the
        skill has it (``SkillSet.files_of``) — before a command runs or a file is read there, so
        a skill's script runs by the path Deep Agents' listing and ``load_skill`` name, and
        finds the files beside it. Each once per attempt; a name the run has no skill of is
        left (the command says what it finds); one that is two skills of its team is refused."""
        given = getattr(runtime.agent, "skills", None)
        written = self._skills.setdefault(runtime, set())
        asked = _SKILLS_READ.get(runtime, set()) | set(NAMED_SKILL.findall(named))
        if not asked - written:
            return
        if given is not None:
            await given.pinned()
        # the agent's, and those the agents of its team that ran carry (``Runtime.skill_sets``)
        held = [(s, await s.pinned()) for s in runtime.skill_sets]
        for name in sorted(asked - written):
            having = [s for s, pinned in held if name in pinned]
            if not having:
                continue
            if len(having) > 1:
                raise ToolError(TWO_SKILLS.format(name=name), source="tools")
            [skills] = having
            try:
                files = await skills.files_of(name)
            except ToolError:
                continue  # its source does not serve it now: said where it was read
            folder = f"{SKILLS_PATH}/{name}"
            for path, data in files.items():
                await box.write(f"{folder}/{path}", data)
            await made_runnable(box, [f"{folder}/{p}" for p, d in files.items() if runnable(d)])
            written.add(name)

    async def _reaping(self, provider: SandboxProvider, runtime: Runtime) -> None:
        """At most every :data:`REAP_SECONDS` per tenant, in the background: the tenant's
        sandboxes whose runs ended without deleting them, deleted."""
        tenant, now = runtime.tenant, time.monotonic()
        last = self._reaped.get(tenant)
        if last is not None and now - last < REAP_SECONDS:
            return
        self._reaped[tenant] = now
        harness = runtime.agent.harness

        async def work() -> None:
            await reap(provider, harness.runs, tenant=tenant)

        await harness.writes.submit("sandbox.reap", work, events=runtime.events)

    async def _given_exec(self, args: dict[str, Any]) -> dict[str, Any]:
        """The harness's own ``sandbox_exec`` (:meth:`code`): a command run only for an agent
        the harness gave it (:func:`gives_exec`); bound by hand (``h.harness_tools()``) to a
        run given a sandbox of its own (``sandbox().tools()``), run in that one — the harness's
        is the fallback; never for one whose framework has a shell of its own — its commands
        stay there — or allows none."""
        runtime = _running()
        if gives_exec(runtime) and code_of(runtime) is self:
            return await self._exec(args)
        theirs = _source(runtime.agent, runtime.added)
        shell_less = getattr(runtime.agent, "codes", None) == "none"  # no framework shell
        if shell_less and theirs is not None and theirs not in (self, code_of(runtime)):
            return await theirs._exec(args)
        raise ToolError(NOT_GIVEN, source="tools")

    async def _exec(self, args: dict[str, Any]) -> dict[str, Any]:
        runtime = _running()
        box = await self.opened(runtime, changes=True)
        await self.with_results(runtime, box)
        await self.with_files(runtime, box)
        command = str(args["command"])
        await self.with_skills(runtime, box, command)
        await self.seen(runtime, box)
        result = await audited(box, command, timeout=runtime.remaining())
        why = hint(result.exit_code, result.stderr, self.spec, result.limit, offline=self.offline)
        kept = await self.outputs_said(runtime, box, command)
        told = {"hint": why, OUTPUTS: kept}
        return result.model_dump() | {k: v for k, v in told.items() if v is not None}

    async def command(self, command: str) -> dict[str, Any]:
        """One command of the current run, as ``sandbox_exec`` answers it (its exit code,
        output, hint and what the user gets of what it wrote): what a framework's own shell
        the harness turns on runs (the OpenAI Agents SDK's ``ShellTool``:
        ``tools.convert.openai_local.given_shell``)."""
        return await self._exec({"command": command})

    async def seen(self, runtime: Runtime, box: Sandbox) -> None:
        """Before the model's first command or file of an attempt: the files its working
        directory holds already (the spec's, an earlier attempt's) are not ones it just left
        beside the kept folder."""
        if runtime not in self._beside:
            await self._now(runtime, box)

    async def outputs_said(self, runtime: Runtime, box: Sandbox, named: str) -> str | None:
        """What the model's command, or the file it wrote (``named``: the command, the path),
        is told with its result, so a file that is not the user's is known at once. One that
        names an :data:`OUTPUTS` folder: the files the kept folder holds (each with its size),
        or that it holds none, with the folder's whole path. The root's ``/outputs`` is that
        folder where the provider maps it (:data:`.base.OUTPUTS_PATH`); another ``outputs``
        (another folder's, an image's own ``/outputs``) is not. One that left a new file under
        the working directory, at any depth, that is not directly in the kept folder: that
        file, by its path, named once; and one it names outside the working directory that is
        a file changed lately (:meth:`_outside`), as it names it, once. ``None`` for none."""
        folder, kept, new, over = await self._now(runtime, box)
        outside = await self._outside(runtime, box, named)
        left_out(runtime, [*new, *outside])
        said = []
        if OUTPUTS in named and (kept or not over):
            said.append((OUTPUTS_HOLD if kept else OUTPUTS_EMPTY).format(folder=folder, files=kept))
        if over:
            said.append(OUTPUTS_OVER.format(folder=folder, files=", ".join(over)))
        if new:
            said.append(OUTPUTS_BESIDE.format(folder=folder, files=_some(new)))
        if outside:
            said.append(OUTPUTS_OUTSIDE.format(folder=folder, files=_some(outside)))
        return " ".join(said) or None

    async def _outside(self, runtime: Runtime, box: Sandbox, command: str) -> list[str]:
        """The paths ``command`` names outside the working directory (:data:`NAMED_OUTSIDE`;
        not one a provider maps into the run's folder: :data:`MAPPED`) that are a file changed
        since the longest a command takes, not named before — what it may have written where
        the user is given nothing: one look (:data:`CHANGED_OUTSIDE`), only when it names one.
        A file it reads that nothing changed lately, a folder, a path that is no file are
        none; nothing it does not name is looked at."""
        where, known = self._beside[runtime]
        inside = (where.rstrip("/"), *MAPPED)
        named = [
            path
            for path in dict.fromkeys(NAMED_OUTSIDE.findall(command))
            if path not in known
            and not any(path == root or path.startswith(f"{root}/") for root in inside)
        ][:BESIDE_NAMED]
        if not named:
            return []
        words = [
            f'"$HOME"{shlex.quote(p[1:])}' if p.startswith("~") else shlex.quote(p) for p in named
        ]
        minutes = math.ceil(self.call_timeout / 60) + 1
        look = CHANGED_OUTSIDE.format(paths=" ".join(words), minutes=minutes)
        found = (await box.exec(look, timeout=self.call_timeout)).stdout.split()
        changed = [named[int(n)] for n in found if n.isdigit() and int(n) < len(named)]
        known.update(changed)
        return changed

    async def written_said(self, runtime: Runtime, box: Sandbox, path: str) -> str | None:
        """What a file the model wrote by its path is told, whichever path: what the kept
        folder holds when the file is in it, else whether the file is the user's — by its
        path, so nothing is left to infer. (Told here, a file beside the kept folder
        is not one its next command left.)"""
        where, known = self._beside[runtime]
        written = posixpath.normpath(posixpath.join(where, in_workdir(path)))
        folder = f"{where.rstrip('/')}/{OUTPUTS}"
        if not written.startswith(f"{folder}/"):
            inside = written.startswith(f"{where.rstrip('/')}/")
            name = posixpath.relpath(written, where) if inside else path
            known.add(name)
            left_out(runtime, [name])
            said = OUTPUTS_BESIDE if inside else OUTPUTS_OUTSIDE
            return said.format(folder=folder, files=path)
        _, kept, _, over = await self._now(runtime, box)
        held = OUTPUTS_HOLD.format(folder=folder, files=kept) if kept else None
        past = OUTPUTS_OVER.format(folder=folder, files=", ".join(over)) if over else None
        return " ".join(p for p in (held, past) if p)

    async def _now(self, runtime: Runtime, box: Sandbox) -> tuple[str, str, list[str], list[str]]:
        """The kept folder's whole path, the files it holds within the size kept (each with its
        size), the files under the working directory this attempt had not seen (none at its
        first look: :meth:`seen`), and the files in the kept folder past the size kept not
        named before — one command (:data:`OUTPUTS_NOW`)."""
        listed = await box.exec(OUTPUTS_NOW, timeout=self.call_timeout)
        where, _, rest = listed.stdout.partition("\n")
        kept, _, beside = f"\n{rest}".partition("\n\n")
        found = [line.strip().partition(" ") for line in kept.splitlines()]
        sized = [(int(size), name) for size, _, name in found if name]
        most = OUTPUT_MAX_BYTES
        files = ", ".join(f"{name} ({size} bytes)" for size, name in sized if size <= most)
        names = [name for name in beside.splitlines() if name]
        first = runtime not in self._beside
        # before the run's first command there: what is not the run's, whichever attempt asks
        runtime.replay.journal.held.setdefault(self.place, names)
        known = self._beside.setdefault(runtime, (where, set()))[1]
        new = [] if first else [name for name in names if name not in known]
        known.update(names)
        over = [f"{OUTPUTS}/{name}" for size, name in sized if size > most]
        past = [name.partition("/")[2] for name in over if name not in known]
        known.update(over)
        return f"{where.rstrip('/')}/{OUTPUTS}", files, new, past

    async def beside(self, runtime: Runtime, box: Sandbox, answer: Any) -> list[tuple[int, str]]:
        """The files of ``box`` beside its :data:`OUTPUTS` that the run wrote (whichever attempt
        and tool of it: all but what the box held before its first command,
        ``Journal.held``) and its ``answer`` names (:func:`_named_by`): each with its size. A
        link, and those past :data:`BESIDE_NAMED`, are noted instead (:func:`left_out`). One
        the box's spec put there is among them once its text is no longer the spec's."""
        held = runtime.replay.journal.held.get(self.place)
        if held is None:  # no command of the run's, no file
            return []
        listed = await box.exec(OUTPUTS_NOW, timeout=self.call_timeout)
        _, _, beside = f"\n{listed.stdout.partition(chr(10))[2]}".partition("\n\n")
        before = {name for name in held if name not in self.spec.files}
        found = _named_by(answer, [n for n in beside.splitlines() if n and n not in before])
        left_out(runtime, found[BESIDE_NAMED:])
        if not found:
            return []
        look = SIZES_OF.format(paths=" ".join(map(shlex.quote, found[:BESIDE_NAMED])))
        sizes = (await box.exec(look, timeout=self.call_timeout)).stdout.splitlines()
        named: list[tuple[int, str]] = []
        for n, _, size in (line.partition(" ") for line in sizes):
            name = found[int(n)]
            if size == "link":
                left_out(runtime, [name])
            elif name not in held or await box.read(name) != _bytes(self.spec.files[name]):
                named.append((int(size), name))
        return named

    async def _read(self, args: dict[str, Any]) -> str:
        runtime = _running()
        path = str(args["path"])
        box = await self.opened(runtime)
        await self.with_results(runtime, box)
        await self.with_files(runtime, box)
        await self.with_skills(runtime, box, path)
        data = await box.read(in_workdir(path))
        if len(data) > READ_BYTES:
            raise ToolError(
                f"{path} is {len(data)} bytes, more than the {READ_BYTES} read at once: read "
                f"a part of it with {EXEC} (head -c, tail -c, sed -n)",
                source="tools",
            )
        return data.decode("utf-8", errors="replace")

    async def _write(self, args: dict[str, Any]) -> str:
        runtime = _running()
        path, data = str(args["path"]), str(args["content"]).encode()
        box = await self.opened(runtime, changes=True)
        await self.seen(runtime, box)
        await box.write(in_workdir(path), data)
        wrote = f"wrote {len(data)} bytes to {path}"
        said = await self.written_said(runtime, box, path)
        return f"{wrote}\n{said}" if said else wrote


def _bytes(text: str | bytes) -> bytes:
    return text.encode() if isinstance(text, str) else text


def _some(files: Sequence[str]) -> str:
    """``files``, the first :data:`BESIDE_NAMED` of them named and the rest counted."""
    more = f" and {len(files) - BESIDE_NAMED} more" if len(files) > BESIDE_NAMED else ""
    return ", ".join(files[:BESIDE_NAMED]) + more


class SandboxTools:
    """A sandbox's three tools, as a tool source (:meth:`SandboxSource.tools`); ``default``:
    the code tool alone (:meth:`SandboxSource.code`)."""

    def __init__(self, source: SandboxSource, *, default: bool = False) -> None:
        self.source = source
        self.default = default

    async def resolve(self) -> list[Tool]:
        """The three tools, ``sandbox_exec`` described with the environment card
        (:meth:`SandboxSource.card`); the default's one tool as it is."""
        if self.default:
            return [self.source._code]
        run, *rest = self.source._tools
        card = await self.source.card()
        if not card:
            return [run, *rest]
        described = run.spec.model_copy(update={"description": f"{run.spec.description} {card}"})
        return [dataclasses.replace(run, spec=described), *rest]


def sandbox(
    provider: SandboxProvider | None = None,
    *,
    image: str | None = None,
    spec: SandboxSpec | None = None,
    call_timeout: float = REMOTE_TIMEOUT_SECONDS,
) -> SandboxSource:
    """A sandbox of the run's own for an agent — granting code execution is this explicit entry:
    ``ReAct(backend=sandbox())``, ``create_deep_agent(**sandbox().deep_agent())``,
    ``agent.tools.use(sandbox().tools())``. ``provider`` makes the sandboxes (else
    :func:`default_provider`'s: Docker where its daemon answers, else the run's own folder on
    this machine); ``image`` is what each is made of (else the provider's), and
    ``spec`` the rest — limits, network (none by default), files; ``call_timeout`` is the most one
    call may take, in seconds (a command past it is killed)."""
    given = spec or SandboxSpec()
    if image is not None:
        given = given.model_copy(update={"image": image})
    return SandboxSource(provider, given, call_timeout)


def default_provider(image: str | None = None) -> SandboxProvider:
    """Where a ``sandbox()`` given no provider works. Nothing fails for want of a sandbox:

    * the tenant's shared container
      (:class:`~trellis.harness.sandbox.shared.SharedDockerSandbox`, of ``image``) when the
      Docker daemon ``DOCKER_HOST`` names answers (:func:`docker_answers`);
    * else the isolation layer the deployment installed (``host.install``), while it can
      isolate here. The layer is never chosen by itself: a run's folder may sit under a parent
      its uid cannot enter;
    * else the run's own folder on this machine, with no isolation: the harness's own shell's
      (:func:`default_sandbox`), said once in the log (:data:`PLAIN`). Where this machine has
      no POSIX ``sh``, :class:`NoShell`: each command refused, saying why.

    The model sees the same command tool either way. ``deny`` refuses the run's own folder as
    it refuses the isolation layer (:data:`HOST_DENIED`)."""
    if docker_answers():
        return SharedDockerSandbox(image)
    layer = host.installed()
    if layer is not None and layer.cannot_isolate() is None:
        return layer
    shell = default_sandbox()
    if shell is None:
        return NoShell(NO_POSIX_SHELL)
    _said_once(PLAIN)
    _PLAIN.add(shell.provider_for())
    return shell.provider_for()


#: What a ``sandbox()`` given no provider says, once a process, where it works in the run's own
#: folder (:func:`default_provider`).
PLAIN: Final = (
    "no Docker daemon answers: a sandbox() given no provider runs its commands on this machine, "
    "in the run's own folder, with no isolation"
)
#: The providers :func:`default_provider` fell back to: the run's own folder on this machine.
_PLAIN: weakref.WeakSet[SandboxProvider] = weakref.WeakSet()


#: Why no agent gets the harness's own shell where this machine has no POSIX shell, said once.
NO_POSIX_SHELL: Final = (
    "no POSIX shell (sh) on this machine's PATH: agents get no shell of the harness's own "
    "(ReAct's execute, sandbox_exec). Put one on PATH (on Windows, Git for Windows' usr\\bin) "
    "or give the agent a sandbox() with a Docker daemon"
)


def default_sandbox() -> SandboxSource | None:
    """The sandbox the harness gives an agent by itself (:func:`code_for`), one per process: a
    working folder of the run's own on this machine, with no isolation
    (``local.LocalFolders``) — as Claude Code's and Kimi Code's own shells run. The harness
    reads that folder with POSIX ``sh`` commands (what it holds, what the user gets of it,
    before and after each of the model's commands, ``ReAct``'s ``execute`` too) and runs
    ``sandbox_exec`` there: where there is no ``sh`` (Windows, unless Git for Windows' is on
    ``PATH``), no shell is given, said once (:data:`NO_POSIX_SHELL`), rather than one whose
    every command fails."""
    if "default" not in _DEFAULT:
        from trellis.harness.sandbox.local import SHELL, LocalFolders  # noqa: PLC0415

        if shutil.which(SHELL) is None:
            log.warning(NO_POSIX_SHELL)
            _DEFAULT["default"] = None
        else:
            _DEFAULT["default"] = sandbox(LocalFolders(limits=Limits()))
    return _DEFAULT["default"]


#: What names a conversation's own folder on this machine (:func:`conversation_folder`).
CONVERSATION: Final = "trellis-c-"
#: Why a conversation's live session is closed before its turn: its folder was reaped.
FOLDER_REAPED: Final = "its working folder was reaped since its last turn"
#: The clock a conversation's folder's idle time is read by (a test's to move).
_clock = time.time


async def conversation_folder(runtime: Runtime) -> None:
    """A framework that works in a folder of this machine (its target has a ``cwd``: Claude
    Code's, Kimi Code's), given none, works in its conversation's own folder:
    one per tenant, user and thread, among the runs' folders of :func:`default_sandbox`
    (``local.LocalFolders``) — never this process's working directory, which every user's runs
    would share. Both CLIs key a session by its folder, so a conversation's turns share one.
    Its label names the conversation's latest run and when that turn began (:data:`TOUCHED`,
    in the label every worker reads), so the reaper (:func:`reap`) removes it, its kept
    results' files with it, once that run has ended and the conversation has been idle
    :data:`IDLE_DAYS` — never between the turns of a live conversation, whose files outside
    ``outputs/`` its next turn works on. A turn after that makes it again at the same path,
    closing first the conversation's session a process of this one kept (it worked in the
    folder that went: ``Adapter.live``), so the turn goes on in a new process, resuming the
    same session. A ``cwd`` the developer gave is left as it is. Either way the folder as the
    turn begins is listed (:func:`_started_in`)."""
    target, options = runtime.agent.target, runtime.framework_options
    if getattr(target, "cwd", "") is not None or options.get("cwd"):
        if hasattr(target, "cwd") or options.get("cwd"):  # the developer's own
            await _started_in(runtime, made=False)
        return  # no such folder (no ``cwd`` field), or the developer's own
    source = default_sandbox()
    if source is None:
        return  # no POSIX shell: no runs' folders
    provider = source.provider_for()
    tenant = runtime.tenant
    labels = {RUN: runtime.run_id, TENANT: tenant, AGENT: runtime.agent_id}
    labels[TOUCHED] = str(int(_clock()))
    ref = SandboxRef(provider=provider.name, id=_conversation_id(runtime), labels=labels)
    _DELETING[(ref.provider, ref.id)] = next(_STEPS)  # a reaper's pass begun before: not its
    await source._reaping(provider, runtime)
    try:
        await provider.attach(ref)
    except SandboxLost:  # reaped since its last turn: a process kept for it worked in the old
        live = getattr(runtime.agent.adapter, "live", None)  # one: the turn starts another
        if live is not None:
            await live.close(runtime.conversation, FOLDER_REAPED)
    box = await provider.create(ref, source.spec)
    options["cwd"] = str(getattr(box, "home", ""))
    await _started_in(runtime, made=True)


async def _started_in(runtime: Runtime, *, made: bool) -> None:
    """The folder a CLI works in on this machine (``Adapter.workdir``; none for one in a
    sandbox), listed as the turn begins: what the turn writes there beside ``outputs/`` is what
    differs (:func:`_folder_beside`). ``made``: the harness made it for the conversation."""
    agent = runtime.agent
    folder = agent.adapter.workdir(agent.target, runtime.framework_options)
    if folder is not None:
        _AT_WORK.setdefault(_place(folder), set()).add(runtime)
        _AT_START[runtime] = (await asyncio.to_thread(_listed, folder), made)


def _place(folder: Path) -> str:
    """``folder`` by its one whole path, however it is named (:data:`_AT_WORK`)."""
    return os.path.realpath(folder)


def leaves(runtime: Runtime) -> None:
    """``runtime``'s attempt has ended, its files given: it is no longer at work in its folder."""
    for folder, runs in list(_AT_WORK.items()):
        runs.discard(runtime)
        if not runs:
            del _AT_WORK[folder]


def _conversation_id(runtime: Runtime) -> str:
    """The id of ``runtime``'s conversation's own folder (:func:`conversation_folder`)."""
    return CONVERSATION + stable_id(runtime.tenant, runtime.user, runtime.conversation)


async def folder_within_budget(runtime: Runtime) -> None:
    """As a turn that worked in its conversation's own folder (:func:`conversation_folder`)
    ends, its outputs kept: the folder measured against its budget (the runs' folders'
    ``Limits.workspace_mib``) — past it, cleared, so the conversation's next turn starts in an
    empty one, and the turn ends with :class:`OverBudget`. A CLI's own commands are not
    measured as they run (they pass no seam of the harness's); ``sandbox_exec``'s are, after
    each (``base.within_budget``)."""
    source, cwd = default_sandbox(), runtime.framework_options.get("cwd")
    if source is None or not cwd:
        return
    provider = source.provider_for()
    ref = SandboxRef(provider=provider.name, id=_conversation_id(runtime))
    try:
        box = await provider.attach(ref)
    except SandboxLost:
        return  # not made here (the developer's folder), or gone
    over_budget = getattr(box, "over_budget", None)
    if str(getattr(box, "home", "")) != cwd or over_budget is None:
        return
    over = await over_budget()
    if over is None:
        return
    log.warning("run %s: its conversation's folder is past its budget: cleared", runtime.run_id)
    await provider.delete(ref)
    raise OverBudget(f"{over}: the conversation's working folder was cleared", source="tools")


def code_for(agent: Agent) -> tuple[SandboxSource | None, list[SandboxTools]]:
    """The sandbox the harness gives ``agent`` by itself (``h.wrap``: ``Agent.code``) and the
    tool source it adds to the agent's tools for it. The framework's own shell first: where
    the agent runs Deep Agents' ``execute`` there itself (``ReAct``'s ``CodeBackend``:
    ``Adapter.code`` says ``"default"``), or has one the harness can turn on
    (``Adapter.give_shell``: a Deep Agents graph of your own — ``agent.codes`` is then
    ``"default"`` too), no tool is added; any other agent gets ``sandbox_exec``
    (:meth:`SandboxSource.code`). Neither ``without=["code"]``, where the deployment says
    ``deny`` (:func:`_given`), for an agent that brings its own (``Adapter.code`` says
    ``"own"``; a ``sandbox()`` among its tools), nor for one the framework's own rule gives no
    shell (``give_shell`` says ``False``)."""
    if "code" in agent.without or agent.codes == "own" or _source(agent) is not None:
        return None, []
    source = _given(agent.harness.settings.host_execution)
    if source is None:
        return None, []
    if agent.codes == "none":
        turned_on = agent.adapter.give_shell(agent.target, default_files)
        if turned_on is False:
            return None, []
        if turned_on:
            agent.codes = "default"
    return source, [source.code()] if agent.codes == "none" else []


def _given(host_execution: str) -> SandboxSource | None:
    """:func:`default_sandbox`, unless the deployment switched commands on this machine off
    (``host_execution`` ``deny``)."""
    return None if host_execution == "deny" else default_sandbox()


def offered(runtime: Runtime, specs: list[ToolSpec]) -> list[ToolSpec]:
    """``specs`` — the framework's own tools — less Deep Agents' ``execute`` on the harness's
    code (``Agent.codes`` ``"default"``: ``ReAct``'s) in a run without it (:func:`code_of`)."""
    if runtime.agent.codes != "default" or code_of(runtime) is not None:
        return specs
    return [s for s in specs if s.name != "execute"]


def worked_in(runtime: Runtime) -> str | None:
    """What a run whose commands run in a sandbox of the harness's is told after its
    instructions (:data:`DELIVERED`: which files the user is given, and that the folder goes
    with the run), whichever shell runs them there — the one the harness gives it by itself
    (:func:`code_of`: ``sandbox_exec``, ``ReAct``'s ``execute``, a framework's own turned on),
    a ``sandbox()`` among its tools, or the backend its framework's shell runs on
    (``Adapter.boxed``: ``ReAct(backend=sandbox())``); ``None`` for any other run (Claude Code
    and Kimi Code are told of their folder as they start: :data:`DELIVERS_HERE`; an OpenAI
    ``SandboxAgent`` after its sandbox's own words)."""
    agent = runtime.agent
    if code_of(runtime) is None and _source(agent, runtime.added) is None:
        return DELIVERED if agent.adapter.boxed(agent.target) else None
    return DELIVERED


def given_code(host_execution: str) -> list[Tool]:
    """The shell for a graph built by hand (``Harness.harness_tools``): the one
    :func:`default_sandbox` gives, unless the deployment says ``deny``."""
    source = _given(host_execution)
    return [source._code] if source is not None else []


def code_of(runtime: Runtime | None) -> SandboxSource | None:
    """The sandbox the harness gave ``runtime``'s agent by itself (:func:`code_for`), unless the
    run is ``without=["code"]``."""
    if runtime is None or not runtime.uses("code"):
        return None
    return getattr(runtime.agent, "code", None)


#: What a command is refused with where two agents of its team carry different skills of one name.
TWO_SKILLS: Final = (
    f"two agents of this team carry different skills named {{name}}: {SKILLS_PATH}/{{name}} "
    "holds one, so rename one of them"
)
#: A skill's folder named in a command or a path (``SandboxSource.with_skills``): its name.
NAMED_SKILL: Final = re.compile(rf"{re.escape(SKILLS_PATH)}/([a-z0-9][a-z0-9-]*)")
#: The skills each attempt's model read (:func:`read_skill`).
_SKILLS_READ: weakref.WeakKeyDictionary[Runtime, set[str]] = weakref.WeakKeyDictionary()


def read_skill(runtime: Runtime | None, name: str) -> None:
    """Noted: ``runtime``'s model read skill ``name`` (``load_skill``, a framework's read of one
    of its files) — the run's sandbox holds it for a command from then on
    (``SandboxSource.with_skills``), whatever the command names."""
    if runtime is not None:
        _SKILLS_READ.setdefault(runtime, set()).add(name)


def skills_read(runtime: Runtime) -> set[str]:
    """The skills ``runtime``'s model read (:func:`read_skill`): those it used (``trail.py``)."""
    return set(_SKILLS_READ.get(runtime, ()))


def holds_skills(runtime: Runtime | None) -> bool:
    """Whether ``runtime``'s commands run in a sandbox of the harness's — the one the harness
    gave its agent (:func:`code_of`), one of its own among its tools or its run's
    (``sandbox()``), or the one its framework's own shell runs on (``Adapter.boxed``:
    ``ReAct(backend=sandbox())``) — which holds the skills it read at
    :data:`.base.SKILLS_PATH` (``SandboxSource.with_skills``): ``load_skill`` names that
    folder. Not for one whose commands run in a shell of its framework's own."""
    if runtime is None:
        return False
    agent = runtime.agent
    given = getattr(agent, "code", None)
    if code_of(runtime) is not None or any(s is not given for s in _sources(agent, runtime.added)):
        return True
    boxed = getattr(getattr(agent, "adapter", None), "boxed", None)
    return bool(boxed is not None and boxed(agent.target))  # its framework's, on ours


def gives_exec(runtime: Runtime) -> bool:
    """Whether the harness gave ``runtime``'s agent its own ``sandbox_exec`` (:func:`code_for`):
    only an agent whose framework has no shell (``Agent.codes`` ``"none"``: a function, a
    LangGraph graph without Deep Agents, an OpenAI agent whose model takes no hosted shell), in
    a run with code. One whose framework has its own — Claude Code's, Kimi Code's, Deep
    Agents' ``execute``, a sandbox of its own — runs its commands there."""
    return getattr(runtime.agent, "codes", None) == "none" and code_of(runtime) is not None


def default_files() -> Any:
    """``ReAct``'s files backend when it is given none: ``backend.CodeBackend`` (its files the
    graph's state, its ``execute`` in the working folder the harness gives the run's agent:
    :func:`default_sandbox`), else ``automatic.JournalBackend`` where none is given."""
    from trellis.harness.sandbox.backend import CodeBackend, JournalBackend  # noqa: PLC0415

    return CodeBackend() if default_sandbox() is not None else JournalBackend()


#: What a sandbox's command on this machine is refused with where the deployment switched host
#: commands off: the isolation layer's, and the run's own folder a ``sandbox()`` given no
#: provider works in when no Docker daemon answers.
HOST_DENIED: Final = (
    "commands on this machine are switched off in this deployment (TRELLIS_HOST_EXECUTION="
    "deny), in the isolation layer and in the run's own folder too: give the sandbox a Docker "
    "daemon, or another provider"
)


def _host_denied(provider: SandboxProvider, runtime: Runtime | None) -> bool:
    """Whether ``provider`` runs commands on this machine (the isolation layer,
    ``HostSandbox``; the run's own folder :func:`default_provider` fell back to) in a run whose
    deployment says ``deny``."""
    here = isinstance(provider, HostSandbox) or any(provider is p for p in _PLAIN)
    if runtime is None or not here:
        return False
    return runtime.agent.harness.settings.host_execution == "deny"


def docker_answers() -> bool:
    """Whether the Docker daemon (``sandbox.docker.docker_host``: a ``unix://`` socket or a
    ``tcp://`` address) answers its ``/_ping`` within :data:`PING_SECONDS`. Any other address
    (Docker Desktop's ``npipe://`` on Windows: set ``DOCKER_HOST=tcp://...`` there) does not."""
    where = docker_host()
    try:
        if where.startswith("unix://"):
            family = getattr(socket, "AF_UNIX", None)  # none on Windows: no such socket there
            if family is None:
                return False
            held = socket.socket(family, socket.SOCK_STREAM)
            held.settimeout(PING_SECONDS)
            held.connect(where.removeprefix("unix://"))
        elif where.startswith("tcp://"):
            name, _, port = where.removeprefix("tcp://").rstrip("/").partition(":")
            held = socket.create_connection((name, int(port or 2375)), timeout=PING_SECONDS)
        else:
            return False
        with held:
            held.sendall(b"GET /_ping HTTP/1.0\r\nHost: docker\r\n\r\n")
            return b" 200 " in held.recv(64)
    except (OSError, ValueError):
        return False


class NoShell:
    """``sandbox()`` where no Docker daemon answers and this machine has no POSIX shell for the
    run's own folder (``why``: :data:`NO_POSIX_SHELL`, said once in the log by
    :func:`default_sandbox`): each command refused with the reason (a ``ConfigurationError``
    the model reads)."""

    name = "none"

    def __init__(self, why: str) -> None:
        self.why = why
        self.said = f"no shell for this run: no Docker daemon answers, and {why}"

    async def create(self, ref: SandboxRef, spec: SandboxSpec | None = None) -> Sandbox:
        raise ConfigurationError(self.said)

    async def attach(self, ref: SandboxRef) -> Sandbox:
        raise ConfigurationError(self.said)

    async def delete(self, ref: SandboxRef) -> None:
        return None

    async def labelled(self, labels: Mapping[str, str]) -> list[SandboxRef]:
        return []


@functools.lru_cache(maxsize=16)
def _said_once(said: str) -> None:
    log.warning("%s", said)


#: What each run was told of its framework's folder (:func:`folder_said`): a file in its
#: ``outputs/`` past the size kept (``outputs/<path>``), a file beside it (its path there, or
#: its whole path outside the folder).
_FOLDER_SAID: weakref.WeakKeyDictionary[Runtime, set[str]] = weakref.WeakKeyDictionary()
#: Each file of the folder a CLI works in on this machine as its turn began, with its change
#: time and size (:func:`_started_in`) — what the turn wrote there is what differs at its end —
#: and whether the harness made that folder, for one conversation (else a ``cwd`` of yours,
#: which other runs may write in meanwhile).
_AT_START: Attached[Runtime, tuple[dict[str, tuple[int, int]], bool]] = Attached("folder_at_start")
#: The attempts at work in each folder of this machine, by its whole path (:func:`_started_in`,
#: until each has ended: :func:`leaves`): runs may share one (a ``cwd`` of yours, a sub-agent's).
_AT_WORK: dict[str, set[Runtime]] = {}
#: What each attempt wrote outside its kept folder, as its calls or the run's end found it
#: (:func:`left_out`), and whether it is in the folder a CLI works in on this machine.
_LEFT_OUT: Attached[Runtime, dict[str, bool]] = Attached("left_out")
#: The files a graph's own state held as its turn ended (Deep Agents' ``files``: its default
#: backend's, whose paths are no folder's), as the state has them (:func:`in_state`).
_IN_STATE: Attached[Runtime, Mapping[str, Any]] = Attached("in_state")
#: The SHA-256 of each file the attempt, or a sub-agent's of its, gave their user, by its name
#: (:func:`_kept`).
_GIVEN: Attached[Runtime, dict[str, str]] = Attached("given")


def left_out(runtime: Runtime, files: Sequence[str], *, folder: bool = False) -> None:
    """Noted: ``runtime``'s run wrote ``files`` outside its kept folder — ``folder``: in the
    folder a CLI works in on this machine. The run's end gives those its answer names, or says
    they are not given (:func:`delivered`)."""
    _LEFT_OUT.setdefault(runtime, {}).update(dict.fromkeys(files, folder))


def in_state(runtime: Runtime, files: Mapping[str, Any]) -> None:
    """The files the graph's own state holds as its turn ends, by their path from its root
    (``/reports/q3.csv``): one the run wrote (:func:`left_out`) and its answer names is given
    from there (:func:`delivered`)."""
    _IN_STATE[runtime] = files


def folder_said(runtime: Runtime, written: Path | None = None) -> str | None:
    """What a run whose framework works in a folder of its own on this machine
    (``Adapter.workdir``: Claude Code's) is told after a call of its own tools, as a sandbox's
    command is (:meth:`SandboxSource.outputs_said`): each file in its :data:`OUTPUTS` past the
    size kept (:data:`OUTPUTS_OVER`), each file it wrote beside that one in the folder it works
    in (:data:`OUTPUTS_BESIDE`: what changed there since the turn began, :func:`_folder_beside`)
    and a file its file tool wrote outside it (``written``, :func:`written_beside`:
    :data:`OUTPUTS_OUTSIDE`), once each; ``None`` for none."""
    agent = runtime.agent
    folder = agent.adapter.workdir(agent.target, runtime.framework_options)
    if folder is None:
        return None
    told = _FOLDER_SAID.setdefault(runtime, set())
    here, over = folder / OUTPUTS, []
    for name, _, size in _outputs_of(here):
        if f"{OUTPUTS}/{name}" not in told and size > OUTPUT_MAX_BYTES:
            over.append(name)
            told.add(f"{OUTPUTS}/{name}")
    wrote = [*_folder_beside(runtime, folder), *written_beside(runtime, written)]
    beside = [name for name in wrote if not os.path.isabs(name)]
    outside = [name for name in wrote if os.path.isabs(name)]
    whole = f"{folder.as_posix()}/{OUTPUTS}"
    said = [
        OUTPUTS_BESIDE.format(folder=whole, files=_some(beside)) if beside else "",
        OUTPUTS_OUTSIDE.format(folder=whole, files=_some(outside)) if outside else "",
        OUTPUTS_OVER.format(folder=whole, files=", ".join(over)) if over else "",
    ]
    return " ".join(p for p in said if p) or None


def written_beside(runtime: Runtime, written: Path | None) -> list[str]:
    """The file a file tool of the run's framework wrote (``written``: its whole path,
    ``Shell.written``) when it is not the user's as it is — neither in the :data:`OUTPUTS` of the
    folder the framework works in, nor directly in that folder (a bare name: kept as a copy,
    ``Runtime.wrote_file``) — by its path there, else its whole path; noted
    (:func:`left_out`), once. None for any other."""
    agent = runtime.agent
    folder = agent.adapter.workdir(agent.target, runtime.framework_options)
    if written is None or folder is None:
        return []
    home = Path(os.path.realpath(folder))
    if written.parent == home or home / OUTPUTS in written.parents:
        return []
    name = written.relative_to(home).as_posix() if home in written.parents else str(written)
    told = _FOLDER_SAID.setdefault(runtime, set())
    if name in told:
        return []
    told.add(name)
    left_out(runtime, [name], folder=home in written.parents)
    return [name]


def _outputs_of(here: Path) -> list[tuple[str, Path, int]]:
    """Each file in the folder ``here`` (an :data:`OUTPUTS`), at any depth, hidden folders
    left out: its path below it, where it is, and its size."""
    found = []
    for path in sorted(here.rglob("*")):
        name = path.relative_to(here)
        if not any(p.startswith(".") for p in name.parts[:-1]):
            found += [(name.as_posix(), path, size) for size, _ in _sized(path)]
    return found


def _listed(folder: Path) -> dict[str, tuple[int, int]]:
    """Each file under ``folder`` but its :data:`OUTPUTS` (hidden folders left out, at most
    :data:`LISTED_MOST`): its path there, with its change time and size."""
    found: dict[str, tuple[int, int]] = {}
    for root, dirs, names in os.walk(folder):
        top = Path(root) == folder
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (top and d == OUTPUTS))
        for name in sorted(names):
            path = Path(root, name)
            try:
                seen = path.lstat()
            except OSError:  # gone since it was listed
                continue
            found[path.relative_to(folder).as_posix()] = (seen.st_mtime_ns, seen.st_size)
            if len(found) >= LISTED_MOST:
                return found
    return found


def _folder_beside(runtime: Runtime, folder: Path) -> list[str]:
    """The files of the conversation's own folder (:func:`conversation_folder`) beside its
    :data:`OUTPUTS` that the turn made or changed — not one a file
    tool wrote by a bare name (``Journal.written``: kept as a copy) — not told before: noted
    (:func:`left_out`). None for a folder not listed as the turn began."""
    start = _AT_START.get(runtime)
    if start is None:
        return []
    told = _FOLDER_SAID.setdefault(runtime, set())
    kept = {Path(p).name for p in runtime.replay.journal.written}
    new = [
        name
        for name, seen in _listed(folder).items()
        if start[0].get(name) != seen and name not in told and name not in kept
    ]
    told.update(new)
    left_out(runtime, new, folder=True)
    return new


def given_name(name: str) -> str:
    """The name a file of :data:`OUTPUTS` at ``name`` (its path below it) is given to the user
    by: its path's parts, each a file name (``files.file_name``: no ``..``, nothing hidden,
    nothing unsafe — refused otherwise), joined by ``-`` (``reports/q3.csv`` is
    ``reports-q3.csv``)."""
    return "-".join(file_name(part) for part in name.split("/"))


async def delivered(runtime: Runtime, answer: Any = None) -> None:
    """The run succeeded: what it wrote for its user is kept in the file store
    (``Runtime.save_file``: named in its journal, announced, served over AG-UI), by
    :func:`given_name`:

    * each file in :data:`OUTPUTS`, at any depth: its sandbox's (:func:`_its_box`: whichever
      attempt worked in it), before the sandbox is deleted; that of the folder its framework
      works in on this machine (``Adapter.workdir``: Claude Code's, Kimi Code's) and of a
      sandbox its framework made itself (``Adapter.outputs``: an OpenAI ``SandboxAgent``'s),
      taken from each when it outlives the run, so a later run does not give it again;
    * each file the framework's own file tools wrote by a bare name in the folder it works in —
      a file the user named without a place — that is not kept yet (:func:`_named`);
    * each file the run wrote beside :data:`OUTPUTS` in one of those places, or in its graph's
      own state (:func:`in_state`), that its ``answer`` names (:func:`_named_by`), as a copy:
      the user was told of it, so they get it. A script the model wrote for itself, which the
      answer does not name, stays where it is.

    One that cannot be kept (its name, its size past :data:`OUTPUT_MAX_BYTES`, a link there:
    :func:`_written`) is left, said in a warning. So is each other file the run wrote that its
    answer names and the user was not given (:data:`LEFT_OUT`): one outside those places, or
    one in a folder runs share that this run's calls do not name."""
    agent, journal = runtime.agent, runtime.replay.journal
    noted = _noted(runtime)  # before the files named by a bare name leave the journal
    source = _source(agent, runtime.added)
    box = await _its_box(runtime, source)
    boxed = (box, source.call_timeout) if box is not None and source is not None else None
    framework = await agent.adapter.outputs(runtime)
    # the names its outputs/ hold: a file named beside one of them is left to it
    given = (
        await _box_outputs(runtime, boxed)
        + await _folder_outputs(runtime)
        + await _framework_outputs(runtime, [f for f in framework if not f.beside])
    )
    await _named(runtime, boxed, but=given)
    # an attempt that runs again finds them in its journal, should the store refuse one
    journal.left_out = {n: noted[n] for n in _named_by(answer, noted)}
    beside = [n for n, mine in journal.left_out.items() if mine][:BESIDE_NAMED]
    done = await _folder_beside_kept(runtime, beside)
    done |= await _state_beside(runtime, list(journal.left_out)[:BESIDE_NAMED])
    if boxed is not None and source is not None:
        done |= await _box_beside(runtime, source, boxed[0], answer)
    done |= set(await _framework_outputs(runtime, [f for f in framework if f.beside], beside=True))
    kept = [str(f["name"]) for f in journal.files]
    last = [n for n in _named_by(answer, _noted(runtime)) if n not in done]
    journal.left_out = {}
    if missed := [n for n in last if not _was_given(n, kept)]:
        runtime.events.warning(EVENT, LEFT_OUT.format(files=_some(missed)))


def _noted(runtime: Runtime) -> dict[str, bool]:
    """The files the run wrote outside its kept folder (:func:`left_out`; those an earlier
    attempt noted before it paused, ``Journal.left_out``), and whether each is the run's own
    in the folder a CLI works in on this machine: in one the harness made for its conversation,
    each; in one of yours, which other runs may write in, each a call of this run's names."""
    agent = runtime.agent
    folder = agent.adapter.workdir(agent.target, runtime.framework_options)
    if folder is not None:
        _folder_beside(runtime, folder)
    noted = dict(runtime.replay.journal.left_out)
    made = _AT_START.get(runtime, ({}, False))[1]  # type: ignore[index]
    for name, there in (_LEFT_OUT.get(runtime) or {}).items():
        mine = there and (made or _called(runtime, name))
        noted[name] = noted.get(name, False) or mine
    return noted


def _called(runtime: Runtime, path: str) -> bool:
    """Whether a call of the run's (its framework's own too, and one still at work) names the
    file at ``path`` in its arguments, by its name."""
    journal = runtime.replay.journal
    ended = [call.args for call, _ in journal.trajectory]  # an earlier attempt's too
    ended += [call.args for _, call, _ in journal.seen.observed]
    word = _word(posixpath.basename(path))
    calls = [*ended, *journal.seen.begun.values()]
    return any(word.search(str(value)) for args in calls for value in args.values())


async def _folder_beside_kept(runtime: Runtime, names: Sequence[str]) -> set[str]:
    """Each of ``names`` (a path in the folder a CLI works in on this machine) kept for the
    run's user, as a copy; those taken in hand. Not a link, one reached through a link, or
    one no longer there."""
    agent = runtime.agent
    folder = agent.adapter.workdir(agent.target, runtime.framework_options)
    if folder is None:
        return set()
    sized = await asyncio.to_thread(_there, folder, names)

    async def read(name: str) -> bytes:
        return await asyncio.to_thread(_written, folder / name)

    await _kept(runtime, sized, read, agent.adapter.name, beside=True)
    return {name for _, name in sized}


def _there(folder: Path, names: Sequence[str]) -> list[tuple[int, str]]:
    """Those of ``names`` that are files in ``folder`` themselves, each with its size."""
    home = folder.resolve()
    itself = [name for name in names if (home / name).resolve() == home / name]
    return [(size, name) for name in itself for size, _ in _sized(home / name)]


async def _state_beside(runtime: Runtime, names: Sequence[str]) -> set[str]:
    """Those of ``names`` that are files of the graph's own state (:func:`in_state`), kept for
    the run's user by their path from its root; those taken in hand."""
    held = _IN_STATE.get(runtime) or {}
    texts = {name: _state_bytes(held[name]) for name in names if held.get(name)}

    async def read(name: str) -> bytes:
        return texts[f"/{name}"]

    sized = [(len(data), name.removeprefix("/")) for name, data in texts.items()]
    await _kept(runtime, sized, read, runtime.agent.adapter.name, beside=True)
    return set(texts)


def _state_bytes(held: Mapping[str, Any]) -> bytes:
    """The bytes of a file of a graph's state (Deep Agents' ``FileData``: text, its lines in an
    older one, or a binary file's base64)."""
    content = held["content"]
    text = content if isinstance(content, str) else "\n".join(content)
    return base64.b64decode(text) if held.get("encoding") == "base64" else text.encode()


async def _box_beside(
    runtime: Runtime, source: SandboxSource, box: Sandbox, answer: Any
) -> set[str]:
    """The files beside the sandbox's :data:`OUTPUTS` the ``answer`` names
    (:meth:`SandboxSource.beside`), kept as copies; those taken in hand."""
    try:
        sized = await source.beside(runtime, box, answer)
    except ToolError:  # lost: said once, by :func:`_box_outputs`
        return set()
    await _kept(runtime, sized, box.read, _shell(runtime), beside=True)
    return {name for _, name in sized}


def _was_given(path: str, given: Sequence[str]) -> bool:
    """Whether one of the files the user was ``given`` has the name of the file at ``path``
    (moved into :data:`OUTPUTS` after it was written: there, or in a folder inside it)."""
    name = posixpath.basename(path)
    return any(g == name or g.endswith(f"-{name}") for g in given)


def _named_by(answer: Any, paths: Iterable[str]) -> list[str]:
    """Those of ``paths`` the run's ``answer`` names, as a whole word in any case: first each by
    its file's own name (``q3.html``), then each by the name of the folder it is directly in
    (``reports``: "the reports folder")."""
    reply = answer if isinstance(answer, str) else json.dumps(answer, default=str)
    reply = reply.replace("\\n", "\n")  # a line's end inside a structured answer's text
    own, folder = [], []
    for path in paths:
        around = posixpath.basename(posixpath.dirname(path))
        if _word(posixpath.basename(path)).search(reply):
            own.append(path)
        elif around and _word(around).search(reply):
            folder.append(path)
    return own + folder


@functools.lru_cache(maxsize=LISTED_MOST)
def _word(name: str) -> re.Pattern[str]:
    """``name`` as a whole word of a text: not a part of a longer name (``a.csv`` in
    ``data.csv``)."""
    return re.compile(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", re.IGNORECASE)


async def _its_box(runtime: Runtime, source: SandboxSource | None) -> Sandbox | None:
    """The run's sandbox: the one this attempt attached, else the one its journal names — an
    attempt that went on from a pause and ran nothing there did not attach it, and what
    earlier attempts wrote in it is the run's all the same. ``None`` with none, or one that
    is gone with no snapshot to make it again from (a warning)."""
    if runtime.sandbox is not None or source is None or runtime.replay.journal.sandbox is None:
        return runtime.sandbox
    try:
        return await source.opened(runtime)
    except ToolError as exc:
        runtime.events.warning(EVENT, f"the run's sandbox was not read for its files: {exc}")
        return None


async def _box_outputs(runtime: Runtime, boxed: tuple[Sandbox, float] | None) -> list[str]:
    """The files in the sandbox's :data:`OUTPUTS`, at any depth, kept; their paths there."""
    if boxed is None:
        return []
    box, timeout = boxed
    try:
        listed = await box.exec(LIST_OUTPUTS, timeout=timeout)
    except ToolError as exc:  # lost since its last call (``SandboxLost``): said, not raised
        runtime.events.warning(EVENT, f"the run's sandbox was not read for its files: {exc}")
        return []
    found = [line.strip().partition(" ") for line in listed.stdout.splitlines()]
    sized = [(int(size), name) for size, _, name in found]
    await _kept(runtime, sized, lambda name: box.read(f"{OUTPUTS}/{name}"), _shell(runtime))
    return [name for _, name in sized]


def _shell(runtime: Runtime) -> str:
    """The tool that runs the model's commands in the harness's sandbox."""
    return EXEC if EXEC in runtime.toolbox else "execute"


async def _folder_outputs(runtime: Runtime) -> list[str]:
    """The files in :data:`OUTPUTS` of the folder the run's framework works in on this
    machine, at any depth, taken out of it (:func:`_taken`) and kept; one that is not kept goes
    back where it was. Their paths there."""
    agent = runtime.agent
    folder = agent.adapter.workdir(agent.target, runtime.framework_options)
    if folder is None:
        return []
    here = folder / OUTPUTS
    mine = here / f".{runtime.run_id}"

    async def read(name: str) -> bytes:
        return await asyncio.to_thread(_written, mine / name)

    async def moved(name: str) -> None:
        await asyncio.to_thread((mine / name).unlink)

    try:
        files = await asyncio.to_thread(_taken, runtime, here, mine)
        sized = [(size, name) for name, _, size in files]
        await _kept(runtime, sized, read, agent.adapter.name, moved=moved)
    finally:
        _back(here, mine)
    return [name for _, name in sized]


def _taken(runtime: Runtime, here: Path, mine: Path) -> list[tuple[str, Path, int]]:
    """The files of ``here`` (the :data:`OUTPUTS` of a folder runs may share) this run gives,
    moved to ``mine``, a hidden folder of its own there — one step of the file system's, so of
    runs that end together, in this process or another, one has each file: the run whose calls
    name it, while it is at work there in this process; one no run's calls name (or several's
    do), the first to end. With those an attempt of this run took before it was cut off."""
    others = _AT_WORK.get(_place(here.parent), set()) - {runtime}
    for name, path, _ in _outputs_of(here):
        if not _called(runtime, name) and any(_called(run, name) for run in others):
            continue  # that run's to give, as it ends
        try:
            (mine / name).parent.mkdir(parents=True, exist_ok=True)
            path.rename(mine / name)
        except FileNotFoundError:  # another run, ending with this one, has it
            continue
        except OSError as exc:
            runtime.events.warning(EVENT, f"the output {name} was not kept: {exc}")
    return _outputs_of(mine)


def _back(here: Path, mine: Path) -> None:
    """What is left in ``mine`` (:func:`_taken`: not kept, each said) back in ``here``, but for
    one another file has the place of since; ``mine`` removed."""
    for name, path, _ in _outputs_of(mine):
        if not (here / name).exists():
            path.rename(here / name)
    shutil.rmtree(mine, ignore_errors=True)


async def _framework_outputs(
    runtime: Runtime, files: Sequence[Left], *, beside: bool = False
) -> list[str]:
    """``files`` of the sandbox the run's framework made itself (``Adapter.outputs``): those in
    its :data:`OUTPUTS` kept, and taken from a sandbox that outlives the run, or (``beside``)
    those beside it, kept as copies; their paths."""
    left = {f.name: f for f in files}

    async def read(name: str) -> bytes:
        return await left[name].read()

    async def taken(name: str) -> None:
        take = left[name].taken
        if take is not None:
            await take()

    sized = [(f.size, f.name) for f in left.values()]
    await _kept(runtime, sized, read, runtime.agent.adapter.name, moved=taken, beside=beside)
    return list(left)


async def _named(
    runtime: Runtime, boxed: tuple[Sandbox, float] | None, *, but: Collection[str] = ()
) -> None:
    """The files the run's framework wrote by a bare name in the folder it works in and that
    are not kept yet (``Journal.written``): each kept for the run's user as :func:`delivered`
    keeps an output — but as a copy, the user having named it there — and then no longer
    noted, so it is kept once. One on this machine is kept only as the run's own call left
    it (a folder runs share: what another wrote there since is never given as this run's),
    said in a warning otherwise; one no longer there is left out; one named in ``but`` (the
    run's ``outputs/`` holds a file of that name) is left to that one. ``boxed``: the run's
    sandbox (and what a command there may take), for the files written in it; without it
    they stay noted."""
    written, made = runtime.replay.journal.written, runtime.agent.adapter.name
    for where, left in list(written.items()):
        path = Path(where)
        if left:  # on this machine
            sized = await asyncio.to_thread(_sized, path)
            read: Callable[[str], Awaitable[bytes]] = functools.partial(_as_left, path, left)
        elif boxed is not None:
            sized, read = await _in_box(boxed, where)
        else:
            continue
        if path.name not in but:
            await _kept(runtime, sized, read, made)
        del written[where]


async def _in_box(
    boxed: tuple[Sandbox, float], where: str
) -> tuple[list[tuple[int, str]], Callable[[str], Awaitable[bytes]]]:
    """The file at ``where`` in the run's sandbox, with its size (none when no file is
    there), and what reads it."""
    box, timeout = boxed
    try:
        found = await box.exec(SIZE_OF.format(path=shlex.quote(where)), timeout=timeout)
    except ToolError:  # lost: said once, by :func:`_box_outputs`
        return [], box.read
    sized = [(int(size), posixpath.basename(where)) for size in found.stdout.split()]
    return sized, lambda _: box.read(where)


async def _as_left(path: Path, left: str, _: str) -> bytes:
    """The bytes of the file at ``path``, when they are what the run's own call left there
    (``left``: their SHA-256)."""
    data = await asyncio.to_thread(_written, path)
    if hashlib.sha256(data).hexdigest() != left:
        raise ToolError("it is no longer what the run's own call wrote there", source="tools")
    return data


def _sized(path: Path) -> list[tuple[int, str]]:
    """The file at ``path``, with its size; none when no file is there."""
    try:
        return [(path.lstat().st_size, path.name)] if path.is_file() else []
    except OSError:  # gone since it was looked for: another run's of the folder took it
        return []


def _written(path: Path) -> bytes:
    """The bytes of the file at ``path`` itself, never of where a link there leads: any file
    this process may read, which the run's own account may not (``files.unfollowed``, so a
    link put there after it was listed is refused too)."""
    try:
        opened = unfollowed(path)
    except FileNotFoundError as exc:
        raise ToolError("it is no longer there", source="tools") from exc
    except OSError as exc:  # ELOOP: a link
        raise ToolError("a link, not a file written there", source="tools") from exc
    with opened:
        return opened.read()


async def _kept(
    runtime: Runtime,
    sized: list[tuple[int, str]],
    read: Callable[[str], Awaitable[bytes]],
    source: str,
    *,
    moved: Callable[[str], Awaitable[None]] | None = None,
    beside: bool = False,
) -> None:
    """Each of ``sized`` (its size and name: its path in :data:`OUTPUTS`, or — ``beside`` — in
    the folder that one is in) read and kept for the
    run's user by :func:`given_name`, ``source`` what made it, then ``moved`` (taken from where
    it was), when given. One past :data:`OUTPUT_MAX_BYTES`, one whose name cannot be given
    (or is another's of them), or that cannot be kept, is left, said in a warning; one the
    store does not take is left, and the run fails (:class:`OutputsNotKept`). One ``beside``
    never takes the place of a file the run gave already; a copy of one is passed over."""
    # a queued run's attempt is made again by agent-runs; nobody makes a direct run's again
    retries = 0 if runtime.worker_id is not None else READ_RETRIES
    kept_for = _watched_by(runtime)
    names = set(_GIVEN.get(runtime) or {}) | {str(f["name"]) for f in runtime.replay.journal.files}
    names = names if beside else set()
    for size, name in sized:
        try:
            if size > OUTPUT_MAX_BYTES:
                raise ToolError(f"{size} bytes, past the {OUTPUT_MAX_BYTES} kept", source="tools")
            given = given_name(name)
            data = await read(name)
            sha = hashlib.sha256(data).hexdigest()
            shas = _GIVEN.get(kept_for[-1]) or {}
            if beside and _was_given(name, [n for n, was in shas.items() if was == sha]):
                continue
            if given in names:
                raise ToolError(f"its name {given} is another output's", source="tools")
            names.add(given)
            for run in kept_for:  # before it waits: a run ending with this one gives it no more
                _GIVEN.setdefault(run, {})[given] = sha
            await retried(
                functools.partial(_saved, runtime, given, data, source),
                retries=retries,
                unless=lambda exc: not isinstance(exc, OutputsNotKept),
            )
        except ToolError as exc:
            runtime.events.warning(EVENT, f"the output {name} was not kept: {exc}")
            continue
        if moved is not None:
            await moved(name)


def _watched_by(runtime: Runtime) -> list[Runtime]:
    """``runtime``, then each run it works for as a sub-agent, to the one its user watches:
    its files are kept for that one (``Runtime.save_file``)."""
    runs = [runtime]
    while runs[-1].parent is not None:
        runs.append(runs[-1].parent)
    return runs


async def _saved(runtime: Runtime, name: str, data: bytes, source: str) -> None:
    """``data`` kept for the run's user as the output ``name``: the store's own error (fsspec's,
    its cloud's: any) is :class:`OutputsNotKept`, which may pass."""
    try:
        await runtime.save_file(name, data, source=source)
    except ToolError:
        raise
    except Exception as exc:
        log.warning("run %s: the file store did not keep an output", runtime.run_id)
        raise OutputsNotKept(
            f"the file store did not keep the output {name}: {exc}", source="tools"
        ) from exc


class OverBudget(HarnessError):
    """A conversation's own folder on this machine took more disk than its budget as its turn
    ended (:func:`folder_within_budget`): the turn ends ``ERROR`` with this (its ``limit``:
    ``"disk"``), its outputs kept first, and the folder is cleared."""

    code = "DISK_BUDGET"
    category = ErrorCategory.POLICY
    retryable = False
    limit = "disk"


class OutputsNotKept(HarnessError):
    """The file store did not take a file of the run's outputs (unreachable, or refusing): the
    run ends ``ERROR`` with this — retryable, as the store may answer again — never raised
    into it; the file is left where it was (its sandbox is kept for the attempt agent-runs
    makes again: ``pipeline._again``; a CLI's ``outputs/`` keeps it)."""

    code = "OUTPUTS_NOT_KEPT"
    category = ErrorCategory.DEPENDENCY
    retryable = True


def card_of(found: ExecResult, *, offline: bool) -> str:
    """The environment card a probe's output makes (:data:`PROBE`): ``Python <version>; installed:
    name version, ...`` — at most :data:`CARD_PACKAGES` named, the rest counted — and, with no
    network, that nothing else can be installed."""
    lines = found.stdout.strip().splitlines()
    if found.exit_code != 0 or not lines:
        return "The sandbox has no Python (python3): run shell commands only."
    version, packages = lines[0], (lines[1].split() if len(lines) > 1 else [])
    named = ", ".join(p.replace("==", " ") for p in packages[:CARD_PACKAGES])
    more = len(packages) - CARD_PACKAGES
    listed = (f"{named} and {more} more" if more > 0 else named) or "the standard library only"
    card = f"Its environment: Python {version}; installed: {listed}."
    if offline:
        card += " It has no network: nothing else can be installed."
    return card


def ref_of(runtime: Runtime, provider: str) -> SandboxRef:
    """The sandbox of ``runtime``'s run: named after it — the same name in every attempt, which
    makes ``create`` idempotent — and labelled with its run, tenant and agent."""
    run_id = runtime.run_id
    labels = {RUN: run_id, TENANT: runtime.tenant, AGENT: runtime.agent_id}
    return SandboxRef(provider=provider, id=name_of(run_id), labels=labels)


async def paused(runtime: Runtime) -> None:
    """The run pauses for a person: the sandbox this attempt worked in snapshotted (the
    snapshot named in its reference, which the pause saves) and paused, as far as its provider
    can. A failure is a warning: the run pauses all the same. Before that, the files its
    framework wrote by a bare name on this machine are kept for its user (:func:`_named`):
    the server that resumes the run may be another, whose disk does not have them (those in
    the sandbox stay with it). What it wrote elsewhere outside :data:`OUTPUTS` is noted in its
    journal (``Journal.left_out``): the attempt that ends the run may name it."""
    runtime.replay.journal.left_out = _noted(runtime)
    try:
        await _named(runtime, None)
    except Exception as exc:  # the store's own error, as it said it
        said = exc.__cause__ if isinstance(exc, OutputsNotKept) else exc
        runtime.events.warning(EVENT, f"the files the run named were not kept: {said}")
    if runtime.sandbox is None:
        return
    journal = runtime.replay.journal
    ref = SandboxRef.model_validate(journal.sandbox)
    try:
        provider = _maker(runtime.agent, runtime.added, ref)  # the one that made it, alone
        if provider is None:
            return
        if isinstance(provider, SupportsSnapshot):
            snapshot = await provider.snapshot(ref)
            journal.sandbox = _recorded(ref.model_copy(update={"snapshot": snapshot}))
        if isinstance(provider, SupportsPause):
            await provider.pause(ref)
    except Exception as exc:
        runtime.events.warning(EVENT, f"the sandbox {ref.id} was not snapshotted and paused: {exc}")
        return
    runtime.events.custom(EVENT, action="paused", sandbox=ref.id)


async def ended(
    agent: Agent, recorded: dict[str, Any] | None, run_id: str, added: Sequence[Any] = ()
) -> None:
    """The run ``run_id`` of ``agent`` ended: the sandbox its journal names (``recorded``:
    ``Journal.sandbox``) deleted by the provider that made it (:func:`_maker`: of the agent's
    sandboxes, or one its code added, ``added``; a command's on the host, the layer's), else
    left to :func:`reap`. A failure is logged — the run's end stands, and :func:`reap` deletes
    the sandbox later."""
    if recorded is None:
        return
    ref = SandboxRef.model_validate(recorded)
    provider = _maker(agent, added, ref)
    if provider is None and ref.provider == HostSandbox.name:
        provider = layer_of(ref)  # a command on the host (isolated_run): the layer's
    # none of the agent's own sandboxes made it (a handoff's specialist's): only the provider
    # that made it deletes it
    if provider is None:
        log.warning("the sandbox %s of run %s is left to the reaper", ref.id, run_id)
        return
    if not _claimed(ref):  # the reaper is deleting it
        return
    try:
        await provider.delete(ref)
    except Exception as exc:
        log.warning("the sandbox %s of run %s was not deleted: %s", ref.id, run_id, exc)
        return
    log.info("the sandbox %s of run %s was deleted", ref.id, run_id)


async def reap(provider: SandboxProvider, runs: RunStore, *, tenant: str) -> list[SandboxRef]:
    """Delete ``tenant``'s sandboxes whose runs have ended — what a run left when its process
    died before deleting its own — and return them. A sandbox whose run the store does not
    know (kept in a process that is gone, without ``RUNS_URL``) is left alone: no store says
    it ended. A conversation's own folder (:func:`conversation_folder`) goes only once the
    conversation has been idle :data:`IDLE_DAYS` too. One whose delete fails is logged and left
    for the next pass."""
    deleted: list[SandboxRef] = []
    since = next(_STEPS)
    for ref in await provider.labelled({TENANT: tenant}):
        if RUN not in ref.labels:  # no run's (made by hand, an older version's): not ours
            log.warning("the sandbox %s names no run: not reaped", ref.id)
            continue
        record = await runs.get(ref.labels[RUN], tenant=tenant)
        # not one its run's end (in this process) is deleting meanwhile
        if _active(ref):  # a conversation's folder its next turn works in
            continue
        if record is not None and record.final and _claimed(ref, since=since):
            try:
                await provider.delete(ref)
            except Exception as exc:  # left for the next pass; the others go on
                log.warning(
                    "the sandbox %s of run %s was not reaped: %s",
                    ref.id,
                    ref.labels[RUN],
                    type(exc).__name__,
                )
                continue
            deleted.append(ref)
    return deleted


def _active(ref: SandboxRef) -> bool:
    """Whether ``ref`` is a conversation's folder whose latest turn began less than
    :data:`IDLE_DAYS` ago (one labelled before turns were dated goes as any run's does)."""
    touched = ref.labels.get(TOUCHED)
    return touched is not None and _clock() - float(touched) < IDLE_DAYS * 86_400


def _spec(
    name: str,
    description: str,
    fields: dict[str, str],
    *,
    side_effects: str,
    idempotent: bool = False,
) -> ToolSpec:
    """A sandbox tool's spec: its string arguments, every one required."""
    properties = {key: {"type": "string", "description": text} for key, text in fields.items()}
    schema = {"type": "object", "properties": properties, "required": list(fields)}
    return ToolSpec(
        name=name,
        description=description,
        input_schema=schema,
        side_effects=side_effects,
        idempotent=idempotent,
    )


def _source(agent: Agent, added: Sequence[Any] = ()) -> SandboxSource | None:
    """The agent's sandbox, else one the run's code (or its backend) added (one at most: two
    would give it two tools of one name), else the one the harness gave it (:func:`code_for`)."""
    return next(_sources(agent, added), None)


def _sources(agent: Agent, added: Sequence[Any]) -> Iterator[SandboxSource]:
    """Each sandbox of the agent's, in :func:`_source`'s order."""
    code = [getattr(agent, "code", None)]  # the one the harness gave the agent: last
    given = (
        s.source if isinstance(s, SandboxTools) else s for s in [*agent.sources, *added, *code]
    )
    return (s for s in given if isinstance(s, SandboxSource))


def _maker(agent: Agent, added: Sequence[Any], ref: SandboxRef) -> SandboxProvider | None:
    """The provider of the agent's sandboxes (:func:`_sources`) that made ``ref``: the one that
    deletes, snapshots and pauses it — not another provider's, whose sandbox it is not (the
    harness's shell ran a command before the run's code added its own: :func:`_same_provider`
    refuses the second's tools in it). ``None`` where none of its sandboxes made it."""
    for source in _sources(agent, added):
        if (provider := source.provider_for()).name == ref.provider:
            return provider
    return None


def _same_provider(ref: SandboxRef, provider: SandboxProvider) -> None:
    """Refused (:class:`SandboxLost`) where the run's sandbox ``ref`` is not one ``provider``
    makes: a run works in one sandbox, and its commands never move to another provider's."""
    if ref.provider != provider.name:
        raise SandboxLost(
            f"the run's sandbox {ref.id} is a {ref.provider} sandbox, and its tools make "
            f"{provider.name} sandboxes now",
            source="tools",
        )


def _running() -> Runtime:
    runtime = current()
    assert runtime is not None  # the bridge runs a tool inside a run
    return runtime


def _recorded(ref: SandboxRef) -> dict[str, Any]:
    return ref.model_dump(mode="json", exclude_none=True)


__all__ = [
    "DockerSandbox",
    "ExecResult",
    "HostSandbox",
    "Limits",
    "NoShell",
    "OutputsNotKept",
    "OverBudget",
    "Sandbox",
    "SandboxLost",
    "SandboxProvider",
    "SandboxRef",
    "SandboxSource",
    "SandboxSpec",
    "SandboxTools",
    "SharedDockerSandbox",
    "SupportsPause",
    "SupportsSnapshot",
    "card_of",
    "code_for",
    "code_of",
    "conversation_folder",
    "default_sandbox",
    "delivered",
    "given_code",
    "gives_exec",
    "holds_skills",
    "isolated_end",
    "isolated_run",
    "offered",
    "read_skill",
    "reap",
    "sandbox",
]
