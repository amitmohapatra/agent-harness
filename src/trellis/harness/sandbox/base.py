"""The provider-neutral sandbox: what a provider implements, and nothing else.

A :class:`SandboxProvider` creates, attaches to and deletes sandboxes, and finds them by
label; a :class:`Sandbox` runs a command and reads and writes a file. That is the whole core,
the part every provider has (Docker, E2B, Daytona, Modal, Vercel...). What only some providers
can do is an optional capability the harness asks for by ``isinstance``:
:class:`SupportsPause` (stop the sandbox's processes while its run waits for a person, resumed
by ``attach``) and :class:`SupportsSnapshot` (keep its filesystem, so a lost sandbox can be
made again). A network limited to some hosts is a spec a provider either enforces or refuses
(``ConfigurationError``), never weakens.

The contract a provider keeps:

* ``create(ref, spec)`` is idempotent by ``ref.id``: a sandbox of that name that exists is
  adopted, not duplicated (an attempt after a crash creates "again"); ``spec.files`` are
  written before the sandbox's first command, and only into a sandbox it made; a ref that
  names a ``snapshot`` is made from it (no files: the snapshot has them);
* ``attach(ref)`` gives the sandbox a ref names, resumed when paused; one that is gone raises
  :class:`SandboxLost` — never a blank replacement;
* ``delete(ref)`` removes the sandbox and its snapshots; deleting one that is gone succeeds;
* a command's non-zero exit is a result, never an error; past ``timeout`` (or cancelled) the
  command is killed, with what it started, and ``TimeoutError`` (or the cancellation) raised;
* an error that may pass (the provider unreachable) propagates as it is: a read is tried again;
* :data:`OUTPUTS_PATH` is, for a command, the working directory's :data:`OUTPUTS` (Docker's a
  link to it, the isolation layer's a mount of it, a folder on this machine's the command read
  so): the folder a model whose framework names every file from the root writes the user's
  files in. A provider that cannot leaves the path its own — what is written there is not the
  user's, and the model is told so with its command's result (``SandboxSource.outputs_said``).
"""

from __future__ import annotations

import re
import shlex
import time
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from trellis.contracts import ToolError
from trellis.harness import telemetry

#: Where code in the sandbox puts the files the user gets — its working directory's: each file
#: directly in it is kept in the file store when the run succeeds (``sandbox.delivered``),
#: before the sandbox is deleted.
OUTPUTS: Final = "outputs"
#: The same folder named from the root, as a kept result is (``/large_tool_results``): what a
#: model whose framework names every file from the root (Deep Agents') writes the user's file
#: in — the live chart case, three adapters' charts left at the root, never given to the user.
#: A command finds the folder here (the provider's: the module's contract), and a file a tool
#: writes or reads by its path is placed in it (:func:`in_workdir`).
OUTPUTS_PATH: Final = f"/{OUTPUTS}"
#: Where the skills a run loaded are in its sandbox, each in a folder of its name, its files as
#: the skill has them (``SandboxSource.with_skills``): the path Deep Agents' listing names
#: (``skills.SKILLS_ROOT``), and ``load_skill`` names for a command — a skill's script runs
#: there. A command finds the folder here (the provider's: the module's contract).
SKILLS_PATH: Final = "/skills"
#: The folder of a run's own holding them, where a provider maps :data:`SKILLS_PATH` to one of
#: its workspace's (a folder on this machine): hidden, never a file the run made for its user.
SKILLS: Final = ".skills"
#: Where the files a conversation's earlier runs kept for its user are in a run's sandbox, each
#: at ``<run>/<name>`` — the path the run is told (``tools.stored.PREFIX``) — placed before a
#: command runs or a file is read there (``SandboxSource.with_files``): copies, so a change to
#: one changes nothing kept (a changed file is the user's from ``outputs/``, a new file). A command
#: finds the folder here (the provider's: the module's contract).
FILES_PATH: Final = "/files"
#: The folder of a run's own holding them, where a provider maps :data:`FILES_PATH` to one of
#: its workspace's (a folder on this machine), as a CLI's own tools find them in the folder
#: it works in (``<cwd>/.files/<run>/<name>``).
FILES: Final = ".files"
#: How a skill's file that runs by its path alone starts (a script's ``#!`` line): written where
#: a framework or sandbox holds it, it is made runnable there (:func:`runnable`).
RUNNABLE: Final = b"#!"


def runnable(data: bytes) -> bool:
    """Whether a skill's file runs by its path alone (:data:`RUNNABLE`): made runnable where it
    is written, as a script is in the skill's own folder — its source keeps no file modes."""
    return data.startswith(RUNNABLE)


def in_workdir(path: str) -> str:
    """``path``, a file a tool names, as the sandbox has it: one in :data:`OUTPUTS_PATH` in the
    working directory's :data:`OUTPUTS` (a relative path), any other as it is."""
    if path == OUTPUTS_PATH or path.startswith(f"{OUTPUTS_PATH}/"):
        return OUTPUTS + path.removeprefix(OUTPUTS_PATH)
    return path


#: What every label the harness gives a sandbox begins with (the ones a provider lists).
PREFIX: Final = "trellis."
#: The labels naming a sandbox's run, its tenant and its agent.
RUN: Final = "trellis.run_id"
TENANT: Final = "trellis.tenant"
AGENT: Final = "trellis.agent_id"
#: The label of a conversation's own working state on this machine (its folder: the
#: harness's ``conversation_folder``): when its latest turn began, in seconds since the epoch.
TOUCHED: Final = "trellis.touched"
#: The days a conversation's working state on this machine (its folder, a CLI's sessions and
#: transcripts) outlives its last turn: the run store keeps what the conversation is, so this
#: is only a later turn's head start.
IDLE_DAYS: Final = 7


class SandboxSpec(BaseModel):
    """What a sandbox is made of: ``image`` (else the provider's), at most ``cpu`` cores and
    ``memory`` MiB (else the provider's limits), its ``network`` — ``"none"``, the default: no
    network at all; ``"open"``; or the hosts it may reach, where the provider can enforce that
    — and the ``files`` it starts with (path, relative to its working directory or absolute →
    content)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image: str | None = None
    cpu: float | None = Field(default=None, gt=0)
    memory: int | None = Field(default=None, gt=0)
    network: Literal["none", "open"] | tuple[str, ...] = "none"
    files: dict[str, str | bytes] = Field(default_factory=dict)


#: A command killed by SIGKILL, as the shell reports it (128 + 9): what the kernel's
#: out-of-memory killer does to a process past its sandbox's memory limit.
KILLED: Final = 137
#: Python's own words for a module it cannot import, and for memory it could not get.
NO_MODULE: Final = re.compile(r"ModuleNotFoundError: No module named '([^'.]+)")
OUT_OF_MEMORY: Final = "MemoryError"
#: What a hint says to do about memory.
IN_PARTS: Final = (
    "Work on the data in parts (read it in chunks, keep only the columns needed) rather than "
    "running it again as it is."
)


#: What a command stopped at one of its limits (``ExecResult.limit``) is told.
LIMIT_HINTS: Final = {
    "cpu": "Stopped: the command used all the CPU time one command may. Make the work smaller "
    "(fewer rows, a cheaper method) or split it into several commands.",
    "memory": "Out of memory: the command went past the memory one command may use. {parts}",
    "processes": "Stopped: the command started more processes than the run may have at once. "
    "Start fewer at a time.",
    "file": "Stopped: the command wrote a file larger than the run may. Write less, or several "
    "smaller files.",
    "files": "Stopped: the command opened more files at once than it may. Close each file once "
    "it is read.",
    "disk": "Failed: the run's files now take more disk than the run may keep. Delete the files "
    "it no longer needs (rm), then go on: each command fails until they fit.",
}


def hint(
    code: int, stderr: str, spec: SandboxSpec, limit: str | None = None, *, offline: bool
) -> str | None:
    """What the sandbox knows about why a command failed that its own output does not say:
    the limit of the isolation layer it hit (``limit``, :data:`LIMIT_HINTS`), the memory limit
    it went past (a SIGKILL, or Python's ``MemoryError``), and — ``offline``: it has no
    network — that a module Python could not import cannot be installed there. ``None`` for
    any other outcome: the command's output says all there is."""
    if limit in LIMIT_HINTS:
        return LIMIT_HINTS[limit].format(parts=IN_PARTS)
    return _hint(code, stderr, spec, offline=offline)


def _hint(code: int, stderr: str, spec: SandboxSpec, *, offline: bool) -> str | None:
    limit = f"{spec.memory} MiB" if spec.memory is not None else "the provider's"
    if code == KILLED:
        return (
            f"Killed (exit {KILLED}): the command went past the sandbox's memory limit "
            f"({limit}), or was killed. {IN_PARTS}"
        )
    if code == 0:
        return None
    if OUT_OF_MEMORY in stderr:
        return (
            f"Out of memory: the command went past the sandbox's memory limit ({limit}). {IN_PARTS}"
        )
    missing = NO_MODULE.search(stderr)
    if missing is None:
        return None
    if offline:
        return (
            f"The module {missing[1]} is not installed in the sandbox, and the sandbox has no "
            "network to install it: use the standard library (csv, json, statistics, sqlite3) "
            "or a module that is installed."
        )
    return (
        f"The module {missing[1]} is not installed in the sandbox: install it (pip install), "
        "then run the command again."
    )


class SandboxRef(BaseModel):
    """Which sandbox, as a run's journal keeps it: the ``provider``'s name, the sandbox's ``id``
    (the name it is created under), its ``labels`` (its run, tenant and agent: what the reaper
    reads) and the ``snapshot`` it can be made again from, when there is one. Never a secret
    or a host path: it travels in the run's checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    id: str
    labels: dict[str, str] = Field(default_factory=dict)
    snapshot: str | None = None


class ExecResult(BaseModel):
    """What a command did: its ``exit_code`` and what it wrote to ``stdout`` and ``stderr``
    (a provider may keep only their end) — and, where the isolation layer ran it
    (``sandbox.isolation``), how long it took (``duration_ms``) and the limit it hit
    (``limit``: ``cpu``, ``memory``, ``processes``, ``file``, ``files``, ``disk``)."""

    model_config = ConfigDict(frozen=True)

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_ms: int | None = None
    limit: str | None = None

    @model_serializer(mode="wrap")
    def _said(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Dumped without the isolation layer's fields when a provider leaves them unset: what a
        command did, as every provider's result has said it."""
        dumped: dict[str, Any] = handler(self)
        return {k: v for k, v in dumped.items() if v is not None or k not in _OPTIONAL}


#: What an :class:`ExecResult` says only when its provider knows it.
_OPTIONAL: Final = frozenset({"duration_ms", "limit"})


class SandboxLost(ToolError):
    """The sandbox a run works in is gone — deleted, expired, or kept where this process cannot
    reach — and cannot be made again: what earlier calls did in it is lost with it."""

    code = "SANDBOX_LOST"


class NoSuchFile(ToolError):
    """A sandbox's read of a path where there is no file: what an agent reads as not found,
    any other failure being said in the sandbox's own words."""


class Sandbox(Protocol):
    """One sandbox, attached: what its tools call."""

    @property
    def ref(self) -> SandboxRef: ...

    async def exec(
        self,
        command: str,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 - the command's, enforced by the provider
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        """Run ``command`` with ``sh -c`` in the working directory, ``env`` added to the
        environment; past ``timeout`` seconds it is killed (``TimeoutError``)."""
        ...

    async def read(self, path: str) -> bytes:
        """A file's content (``ToolError`` when there is none at ``path``)."""
        ...

    async def write(self, path: str, data: bytes) -> None:
        """Write a file, its directories made as needed."""
        ...


async def made_runnable(box: Sandbox, paths: Sequence[str]) -> None:
    """``paths`` in ``box`` made runnable (``chmod +x``): a skill's scripts written there that
    run by their path alone (:func:`runnable`). Nothing is run for none."""
    if paths:
        await box.exec("chmod +x " + " ".join(shlex.quote(p) for p in paths))


class SandboxProvider(Protocol):
    """Where sandboxes come from (``name``: what a :class:`SandboxRef` says)."""

    @property
    def name(self) -> str: ...

    async def create(self, ref: SandboxRef, spec: SandboxSpec) -> Sandbox: ...

    async def attach(self, ref: SandboxRef) -> Sandbox: ...

    async def delete(self, ref: SandboxRef) -> None: ...

    async def labelled(self, labels: Mapping[str, str]) -> list[SandboxRef]:
        """The sandboxes that have all ``labels``, each with its :data:`PREFIX` labels."""
        ...


@runtime_checkable
class SupportsPause(Protocol):
    """A provider that can stop a sandbox's processes while its run waits (``attach`` resumes
    it)."""

    async def pause(self, ref: SandboxRef) -> None: ...


@runtime_checkable
class SupportsSnapshot(Protocol):
    """A provider that can keep a sandbox's filesystem: the snapshot's id, which ``create``
    makes the sandbox again from (``SandboxRef.snapshot``) and ``delete`` removes."""

    async def snapshot(self, ref: SandboxRef) -> str: ...


#: The longest command an audit record keeps (as the isolation layer's).
AUDIT_CHARS: Final = 8_192


async def audited(
    box: Sandbox,
    command: str,
    *,
    timeout: float | None,  # noqa: ASYNC109 - the command's
) -> ExecResult:
    """``box.exec`` of a model's command, its audit record — the command, its exit code, how
    long it took, the time limit when it hit it, the sandbox — on the tool call's span
    (``telemetry.command``, ``where="sandbox"``)."""
    started = time.monotonic()
    try:
        result = await within_budget(box, await box.exec(command, timeout=timeout))
    except TimeoutError:
        recorded(box, command, None, started, "time")
        raise
    recorded(box, command, result.exit_code, started, "disk" if result.limit == "disk" else None)
    return result


def past_budget(used: int | None, budget_mib: int) -> str | None:
    """What says a run's files take ``used`` bytes of disk, past its ``budget_mib``; ``None``
    within it, or not measured (``used`` ``None``: never taken for past it)."""
    if used is None or used <= budget_mib * 1024 * 1024:
        return None
    return (
        f"the run's files take {used // (1024 * 1024)} MiB of disk, past the {budget_mib} MiB "
        "the run may keep"
    )


async def within_budget(box: Sandbox, result: ExecResult) -> ExecResult:
    """``result`` of a model's command in ``box`` — failed (``limit: "disk"``, said in its
    ``stderr``, its exit code non-zero) where the run's workspace now takes more disk than its
    budget (an isolation layer's: ``Workspace.over_budget``; the runs' folders on this machine
    given ``limits``: ``local.Folder.over_budget``); as it is in any other sandbox, which has
    no budget of the harness's."""
    over_budget = getattr(box, "over_budget", None)
    over = await over_budget() if over_budget is not None else None
    if over is None:
        return result
    said = f"{result.stderr.rstrip()}\n{over}".lstrip()
    return result.model_copy(
        update={"exit_code": result.exit_code or 1, "stderr": said, "limit": "disk"}
    )


def recorded(
    box: Sandbox, command: str, code: int | None, started: float, limit: str | None
) -> None:
    """A model's command's audit record (:func:`audited`'s), for what runs one itself."""
    record = {
        "sandbox": box.ref.id,
        "command": command[:AUDIT_CHARS],
        "exit_code": code,
        "duration_ms": round((time.monotonic() - started) * 1000, 3),
        "limit": limit,
    }
    telemetry.command(record, where="sandbox")
