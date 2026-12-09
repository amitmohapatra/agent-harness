"""The run's kept results as real files for an agent whose own shell runs on this machine
(Claude Code's ``Bash`` and ``Read``; Kimi Code's, run with no ``sandbox=``).

A kept result lives in the run's journal (``tools.results.keep``): ``read_file`` and
``query_result`` read it by its name, ``/large_tool_results/<id>``, and a sandbox the harness
gives the agent holds it as a file at that name (``SandboxSource.with_results``). A CLI's own
shell on this machine found nothing there, and a model told a result "was saved in the
filesystem at this path" runs a command over that path first (the complex suite's Claude and
Kimi arms: ``No such file or directory``, then rows typed back out by the model).

So for such an agent every result its run reads is also a file in a folder of the harness's
own (:func:`folder_for`: under the XDG data folder, one per user and conversation, each folder
``0700`` and each file ``0600`` whatever the umask, the service's user's — as the CLI it starts
is), and that file's path is the one the agent is told (:func:`told`): the stub, a table's note,
a query's answer and a page's hint name it, ``read_file`` and ``query_result`` take it as they
take the result's name (:func:`virtual`), and the agent's command and its ``Read`` open it.
The files are written as the sandbox's are: before the agent's first call of its own in an
attempt, and before each later one for what was kept since (:func:`materialised`, from the
adapters' governance of each call) — an earlier turn's result held by reference read then, a
result its conversation no longer holds removed. The folder is the conversation's, so a later
turn finds an earlier turn's file at the path it was told.

An agent whose shell is the run's sandbox (Kimi given ``sandbox=``) is told the result's own
name, which the sandbox holds (:func:`own_shell` with no folder). Where the folder cannot be
made, the agent is told so with the path and the cause, and not a path that does not exist
(:data:`UNWRITTEN`); a file that could not be written is said so to the call that names it
(:func:`refused`).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from trellis.contracts import stable_id
from trellis.harness.runtime import current

#: The folder under the XDG data folder's ``trellis`` that holds the files; its mode and the
#: files' (the service's user's alone, whatever the umask).
RESULTS: Final = "results"
FOLDER_MODE: Final = 0o700
FILE_MODE: Final = 0o600
#: How long a conversation's folder no turn wrote to is kept: as long as Claude Code's own
#: copies of its transcripts on a worker (``adapters.claude.TRANSCRIPT_DAYS``).
KEPT_DAYS: Final = 7
#: The name a kept result has (``tools.results.PREFIX``), with its ``/``.
KEPT: Final = "/large_tool_results/"
#: What a kept result's note says of its file to an agent whose own shell is on this machine,
#: in place of the sandbox's (``tools.results.CODE``).
ON_THIS_MACHINE: Final = (
    "The whole result is also the file {path} on this machine, for what a query cannot make: "
    "a chart, a formatted workbook, a script of your own. Read that file in code with {tool} "
    "(a command opens it at that path); never type its values into a command."
)
#: ... and where its folder could not be made, why: no command looks for the file.
UNWRITTEN: Final = (
    "It is not a file your {tool} can open: {path} could not be written ({cause}). Read it with "
    "read_file and query_result."
)


@dataclass
class OwnShell:
    """The agent's own shell in a run (``Runtime.own_shell``): its tool's name; the folder its
    run's kept results are written to on this machine (``None``: the shell is the run's
    sandbox, which holds them at their own names); why that folder could not be made
    (``None``: it was); the results written this attempt; and the files that could not be,
    with why."""

    tool: str
    folder: Path | None
    problem: str | None = None
    written: set[str] = field(default_factory=set)
    failed: dict[str, str] = field(default_factory=dict)


def folder_for(tenant: str, user: str, conversation: str) -> Path:
    """The folder ``tenant``'s ``user``'s kept results of ``conversation`` are written to:
    ``$XDG_DATA_HOME/trellis/results/<user>/<conversation>`` (else ``~/.local/share``; else,
    with no home, a folder of this user's in the system's temporary folder), named by stable
    ids: the same for every turn of the conversation, another for every other user."""
    return user_folder(tenant, user) / stable_id(conversation, prefix="c_")


def user_folder(tenant: str, user: str) -> Path:
    """The folder of ``tenant``'s ``user``'s conversations' folders (:func:`folder_for`): what
    the CLI's own read rules let it read, as they let it read its user's Claude Code folder."""
    base = os.environ.get("XDG_DATA_HOME") or _home_data()
    return Path(base) / "trellis" / RESULTS / stable_id(tenant, user, prefix="u_")


def _home_data() -> str:
    try:
        return str(Path.home() / ".local" / "share")
    except RuntimeError:  # no home: $HOME unset and no entry in the user database
        return str(Path(tempfile.gettempdir()) / f"trellis-{os.getuid()}")


def own_shell(runtime: Any, tool: str, folder: Path | None) -> OwnShell:
    """``runtime``'s agent runs commands with ``tool``: on this machine, its kept results
    written in ``folder`` (made here, the service's user's alone; its user's folders no turn
    wrote to for :data:`KEPT_DAYS` removed), or in the run's sandbox (``None``). A folder that
    cannot be made is said, with why, where its path would be told (:func:`note`)."""
    shell = OwnShell(tool, folder)
    if folder is not None:
        try:
            _made(folder)
        except OSError as exc:
            shell.problem = f"{_cause(exc)}: {exc.filename or folder}"
        else:
            _swept(folder)
    runtime.own_shell = shell
    return shell


def _made(folder: Path) -> None:
    """``folder``, its user's and the results' folder made ``0700`` (set so if they were there),
    each this user's (another's is refused: one made first in a shared temporary folder)."""
    folder.mkdir(parents=True, exist_ok=True, mode=FOLDER_MODE)
    for made in (folder.parent.parent, folder.parent, folder):
        if made.stat().st_uid != os.getuid():
            raise PermissionError(1, "another user's folder", str(made))
        made.chmod(FOLDER_MODE)
    probe = tempfile.NamedTemporaryFile(dir=folder, prefix=".probe-")  # noqa: SIM115 - closed here
    probe.close()


def _swept(folder: Path) -> None:
    """The user's other conversations' folders no turn wrote to for :data:`KEPT_DAYS` removed."""
    before = time.time() - KEPT_DAYS * 86_400
    for other in folder.parent.iterdir():
        if other != folder and other.is_dir() and other.stat().st_mtime < before:
            shutil.rmtree(other, ignore_errors=True)


def _cause(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


def _name(path: str) -> str | None:
    """The file name of the kept result ``path`` (``None``: not a kept result's name)."""
    name = path[len(KEPT) :] if path.startswith(KEPT) else ""
    return name if name and "/" not in name and name not in (".", "..") else None


def _host(runtime: Any) -> OwnShell | None:
    """``runtime``'s agent's own shell when it is on this machine, with its folder made."""
    shell = getattr(runtime, "own_shell", None)
    if shell is None or shell.folder is None or shell.problem is not None:
        return None
    return shell


def _folder(runtime: Any) -> Path | None:
    """The folder of ``runtime``'s agent's own shell on this machine, made (:func:`_host`)."""
    shell = _host(runtime)
    return None if shell is None else shell.folder


async def materialised(runtime: Any) -> None:
    """Every result ``runtime``'s run reads — its own and its conversation's earlier turns',
    those held by reference read now (``tools.query.load``) — a file in its agent's folder
    (:func:`own_shell`), as the sandbox writes them before a command runs there; files of
    results the conversation no longer holds removed."""
    shell = _host(runtime)
    if shell is None:
        return
    from trellis.harness.tools import query  # noqa: PLC0415 - it imports this

    assert shell.folder is not None  # _host
    await query.load(runtime)
    kept = query.saved(runtime)
    names = {path: _name(path) for path in kept}
    for path, name in names.items():
        target = shell.folder / name if name is not None else None
        if target is None or (path in shell.written and target.is_file()):
            continue
        try:
            _written(shell.folder, target, kept[path].encode())
        except OSError as exc:
            shell.failed[str(target)] = _cause(exc)
        else:
            shell.written.add(path)
            shell.failed.pop(str(target), None)
    held = set(names.values())
    for found in shell.folder.iterdir():
        if found.name not in held and not found.name.startswith("."):
            found.unlink(missing_ok=True)


def _written(folder: Path, target: Path, data: bytes) -> None:
    """``data`` as ``target``, ``0600``, replaced whole: a command never reads half of it."""
    fd, made = tempfile.mkstemp(dir=folder, prefix=".kept-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.chmod(made, FILE_MODE)
        os.replace(made, target)
    except OSError:
        Path(made).unlink(missing_ok=True)
        raise


def refused(runtime: Any, args: Mapping[str, Any]) -> str | None:
    """What a call of the agent's own (``args``) that names a kept result's file that could not
    be written is answered with (:data:`UNWRITTEN`); ``None`` for any other call."""
    shell = _host(runtime)
    if shell is None or not shell.failed:
        return None
    given = json.dumps(args, default=str)
    for path, cause in shell.failed.items():
        if path in given:
            return UNWRITTEN.format(tool=shell.tool, path=path, cause=cause)
    return None


def reads(runtime: Any) -> list[str]:
    """What ``runtime``'s agent's own shell is let read of the kept results' files (``[]``:
    none): its user's folder (:func:`user_folder`), the same for each of its conversations,
    so a session a conversation keeps (Claude's) is started with the same rules every turn."""
    folder = _folder(runtime)
    return [] if folder is None else [str(folder.parent)]


def tool(runtime: Any) -> str | None:
    """The tool ``runtime``'s agent runs commands with over its kept results' files: its own
    shell's, in the run's sandbox or with its folder made on this machine (``None``: none)."""
    shell = getattr(runtime, "own_shell", None)
    if shell is None or (shell.folder is not None and shell.problem is not None):
        return None
    return str(shell.tool)


def told(path: str, runtime: Any = None) -> str:
    """The path the run's agent is told for the kept result ``path``: its file in the folder of
    the agent's own shell on this machine, else ``path`` as it is."""
    folder = _folder(runtime or current())
    name = _name(path)
    return path if folder is None or name is None else str(folder / name)


def virtual(path: str, runtime: Any = None) -> str:
    """The kept result's name (``/large_tool_results/<id>``) for ``path`` its agent was told
    (:func:`told`); any other path as it is."""
    folder = _folder(runtime or current())
    if folder is None:
        return path
    head = f"{folder}/"
    name = path[len(head) :] if path.startswith(head) else ""
    return path if _name(f"{KEPT}{name}") is None else f"{KEPT}{name}"


def note(path: str, sandboxed: str, tool: str | None) -> str | None:
    """What the note of the kept result ``path`` says of it as a file: ``sandboxed``
    (``tools.results.CODE``) for a run whose code runs in a sandbox with ``tool``, or whose
    agent's own shell is the run's sandbox; for an agent's own shell on this machine, the file
    it is (:data:`ON_THIS_MACHINE`), or why there is none (:data:`UNWRITTEN`); ``None`` for a
    run with neither."""
    runtime = current()
    shell = getattr(runtime, "own_shell", None)
    if tool is not None:
        return sandboxed.format(path=path, tool=tool)
    if shell is None:
        return None
    if shell.folder is None:  # its shell is the run's sandbox: the result's own name
        return sandboxed.format(path=path, tool=shell.tool)
    if shell.problem is not None:
        return UNWRITTEN.format(tool=shell.tool, path=shell.folder, cause=shell.problem)
    return ON_THIS_MACHINE.format(path=told(path, runtime), tool=shell.tool)
