"""A run's working folder on this machine, with no isolation: what the harness gives an agent
that has no shell of its own (``sandbox.code_for``), as Claude Code's ``Bash`` and Kimi Code's
shell run — a command with ``sh -c`` as the service's own user, with its environment, in a
folder made for the run, which is its ``HOME`` too (``TMPDIR`` its ``.tmp``: :meth:`Folder.
_own`). Nothing confines it: ``sandbox()`` (Docker, the isolation layer the
deployment installed, a provider of yours) is the isolated one, and works in this folder where
there is none of them; ``TRELLIS_HOST_EXECUTION=deny`` is the switch that turns this one off
(``host``).

:class:`LocalFolders` is the provider (``name`` ``"local"``): each run's folder is made under
``root`` (else :func:`default_root`: the system's temporary folder) at its first command, and
removed with its run as any sandbox is (``sandbox.ended``, the reaper); its labels are kept in
a file beside it, and it starts with the folder the user's files are written in
(``sandbox.OUTPUTS``). The run's kept results, which the model names at ``/large_tool_results``,
are files of the folder (:data:`RESULTS`), so are its conversation's kept files, which it names
at ``/files/<run>/<name>`` (``.files/``), and its outputs folder named from the root
(``/outputs``) is the folder's: a command or a path naming either is read as the folder's
(:meth:`Folder.placed`), since nothing on a plain host puts a folder of the run's at those
paths: the machine's own ``/outputs``, which every run would share, is not the one a run names.
Only the command's text, and a path a file tool is given, are read so: a path a script builds,
or one in a file it runs, is the machine's (nothing confines this folder).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import signal
import site
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from trellis.contracts import ToolError
from trellis.harness.sandbox.base import (
    FILES,
    FILES_PATH,
    OUTPUTS,
    OUTPUTS_PATH,
    SKILLS,
    SKILLS_PATH,
    TENANT,
    ExecResult,
    NoSuchFile,
    SandboxLost,
    SandboxRef,
    SandboxSpec,
    past_budget,
)
from trellis.harness.sandbox.docker import OUTPUT_BYTES, _Tail
from trellis.harness.sandbox.isolation import READ_MAX_BYTES, RESULTS_PATH, Limits, _drain

log = logging.getLogger("trellis.sandbox")

#: The shell a run's commands run in (``sh -c``): POSIX's, on every system that has one.
SHELL: Final = "sh"
#: The folder, under the system's temporary one, that holds the runs' folders by default.
ROOT: Final = "trellis-runs"
#: The folder of a run's folder that holds its kept results (``RESULTS_PATH`` names it).
RESULTS: Final = ".results"
#: Where the labels of the runs' folders are kept, under the root.
LABELS: Final = ".labels"
#: What the name of a folder being removed starts with (:meth:`LocalFolders.delete`).
GONE: Final = ".gone-"
#: ``OUTPUTS_PATH`` in a command's text, not the start of another name (``/outputs_v2``,
#: ``/outputs.old``); :func:`starts_path` says whether it is a path of its own there.
NAMED_OUTPUTS: Final = re.compile(rf"{re.escape(OUTPUTS_PATH)}(?![\w.-])")
#: ``SKILLS_PATH`` in a command's text, so (``/skills_old`` is another name).
NAMED_SKILLS: Final = re.compile(rf"{re.escape(SKILLS_PATH)}(?![\w.-])")
#: ``FILES_PATH`` in a command's text, so (``/files_v2`` is another name; ``$HOME/files`` is the
#: end of another path: :func:`starts_path`).
NAMED_FILES: Final = re.compile(rf"{re.escape(FILES_PATH)}(?![\w.-])")
#: What a path of its own follows in a command or the code it runs: a space, a shell's
#: operator, an option's ``=``, a call's, list's or object's opening.
OPENS: Final = frozenset(" \t\n=<>(;|&,[{")
#: The letters a string may start with in code (Python's ``f"..."``, ``r'...'``).
PREFIXES: Final = "fFrRbBuU"


def starts_path(text: str, at: int) -> bool:
    """Whether the ``OUTPUTS_PATH`` (or ``SKILLS_PATH``) at ``at`` in ``text`` is a path of its
    own: at the start, after one of :data:`OPENS`, or opening a quoted string that follows one
    (``ls "/outputs"``, ``open(f'/outputs/a.png')``). Not the end of another path (``/mnt/outputs``,
    ``$HOME/outputs``, ``~/outputs``, ``*/outputs``, ``$(pwd)/outputs``), of a closed string
    (``"$PWD"/outputs``) or of one joined to another (``os.getcwd() + '/outputs'``)."""
    if at == 0 or text[at - 1] in OPENS:
        return True
    if text[at - 1] not in "'\"":
        return False
    before = text[: at - 1]
    head = before.rstrip(PREFIXES)
    if len(before) - len(head) > 2 or head.rstrip().endswith("+"):
        return False
    return not head or head[-1] in OPENS


def default_root() -> Path:
    """Where the runs' folders are made unless a root is given: under the system's temporary
    folder (``TMPDIR``'s)."""
    return Path(tempfile.gettempdir()) / ROOT


class Folder:
    """One run's folder, as its tools use it (the ``Sandbox`` protocol)."""

    def __init__(self, ref: SandboxRef, home: Path, limits: Limits | None = None) -> None:
        self._ref = ref
        self.home = home
        self.limits = limits

    async def over_budget(self) -> str | None:
        """What says the folder takes more disk than its budget (``Limits.workspace_mib``, as an
        isolation layer's workspace: ``base.past_budget``), else ``None`` — with no budget, or
        not measured (``du`` failed; said in the log)."""
        if self.limits is None:
            return None
        ran = await self.exec("du -skx -- .")
        kib = ran.stdout.split()[:1]
        if ran.exit_code != 0 or not kib or not kib[0].isdigit():
            log.warning("the folder %s was not measured: exit %s", self._ref.id, ran.exit_code)
            return None
        return past_budget(int(kib[0]) * 1024, self.limits.workspace_mib)

    @property
    def ref(self) -> SandboxRef:
        return self._ref

    def placed(self, text: str) -> str:
        """``text`` (a command, a path) with the run's own folders named where they are: its
        kept results (:data:`RESULTS`) in place of ``RESULTS_PATH``, its outputs folder in place
        of ``OUTPUTS_PATH``, the skills it loaded (``SKILLS``) in place of ``SKILLS_PATH`` and its
        conversation's kept files (``FILES``) in place of ``FILES_PATH``, where each is a path of
        its own (:func:`starts_path`; the folder's own path, should it start so, as it is).
        Named with ``/`` on every system: a shell reads a ``\\`` as an escape (on Windows, Git
        for Windows' ``sh``)."""
        home = self.home.as_posix()

        def own(folder: str, given: str) -> Callable[[re.Match[str]], str]:
            def named(found: re.Match[str]) -> str:
                at = found.start()
                if given.startswith(home, at) or not starts_path(given, at):
                    return found[0]
                return f"{home}/{folder}"

            return named

        outputs = NAMED_OUTPUTS.sub(own(OUTPUTS, text), text)
        skills = NAMED_SKILLS.sub(own(SKILLS, outputs), outputs)
        files = NAMED_FILES.sub(own(FILES, skills), skills)
        return files.replace(RESULTS_PATH, f"{home}/{RESULTS}")

    async def exec(
        self,
        command: str,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 - the command's, killed past it
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        started = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            SHELL,
            "-c",
            self.placed(command),
            cwd=self._live(),
            env={**os.environ, **self._own(), **(env or {})},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # its own process group: killed whole past its time
        )
        out, err = _Tail(OUTPUT_BYTES), _Tail(OUTPUT_BYTES)
        try:
            code = await asyncio.wait_for(_ended(proc, out, err), timeout)
        except BaseException:  # past its time, or its call cancelled: every process of it
            _killed(proc)
            await _exited(proc)
            raise
        return ExecResult(
            exit_code=128 - code if code < 0 else code,
            stdout=out.text(),
            stderr=err.text(),
            duration_ms=int((time.monotonic() - started) * 1000),
        )

    async def read(self, path: str) -> bytes:
        where = self._where(path)
        if not where.exists():
            raise NoSuchFile(f"there is no file {path} in the working folder", source="tools")
        if not where.is_file():
            raise ToolError(f"{path} in the working folder is not a file", source="tools")
        if where.stat().st_size > READ_MAX_BYTES:
            raise ToolError(
                f"{path} is more than the {READ_MAX_BYTES} bytes read at once: read a part of "
                "it with a command",
                source="tools",
            )
        return await asyncio.to_thread(where.read_bytes)

    async def write(self, path: str, data: bytes) -> None:
        where = self._where(path)

        def work() -> None:
            where.parent.mkdir(parents=True, exist_ok=True)
            where.write_bytes(data)

        await asyncio.to_thread(work)

    def _where(self, path: str) -> Path:
        """``path`` as a file of this machine: a relative one in the folder, an absolute one as
        it is (a kept result's in the folder: :meth:`placed`)."""
        return Path(self._live()) / self.placed(path)

    def _own(self) -> dict[str, str]:
        """A command's ``HOME`` and ``TMPDIR``: the folder and its ``.tmp`` (made), so ``~``
        is the run's, never the service's home; what reads the service's own there — Python's
        user packages, the caches (pip, uv), git's identity — pointed at it, unless the
        service's environment names its own."""
        tmp = self.home / ".tmp"
        tmp.mkdir(exist_ok=True)
        real = Path.home()
        kept = {"PYTHONUSERBASE": site.getuserbase(), "XDG_CACHE_HOME": str(real / ".cache")}
        if (real / ".gitconfig").is_file():
            kept["GIT_CONFIG_GLOBAL"] = str(real / ".gitconfig")
        return {
            **{k: v for k, v in kept.items() if k not in os.environ},
            "HOME": str(self.home),
            "TMPDIR": str(tmp),
        }

    def _live(self) -> str:
        if not self.home.is_dir():
            raise SandboxLost(f"the working folder {self._ref.id} is gone", source="tools")
        return str(self.home)


def _killed(proc: asyncio.subprocess.Process) -> None:
    """``proc`` and every process it started (its own process group: ``start_new_session``)
    killed; where the system has no process groups (Windows), ``proc`` itself."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        killpg = getattr(os, "killpg", None)
        if killpg is not None:
            killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()


async def _ended(proc: Any, out: _Tail, err: _Tail) -> int:
    """The command's exit code once it ended, the end of what it printed in ``out`` and ``err``."""
    await asyncio.gather(_drain(proc.stdout, out), _drain(proc.stderr, err))
    return int(await proc.wait())


async def _exited(proc: asyncio.subprocess.Process) -> None:
    """Once ``proc`` killed has exited. Not ``proc.wait()``: on Python 3.12, called before the
    exit is seen, it returns only once the process's pipes are closed too, which a process it
    started still holds where the kill could not reach it (no process groups: Windows), for as
    long as that one runs."""
    while proc.returncode is None:  # noqa: ASYNC110 - the event loop's child watcher sets it
        await asyncio.sleep(0.01)


class LocalFolders:
    """The runs' folders on this machine, with no isolation (the module's words): ``root``
    holds them (else :func:`default_root`)."""

    name = "local"

    def __init__(self, root: str | Path | None = None, *, limits: Limits | None = None) -> None:
        self.root = Path(root) if root is not None else default_root()
        #: what each folder may keep (``workspace_mib``), measured after each of the model's
        #: commands (``base.within_budget``) and as a conversation's turn ends; none: no budget
        self.limits = limits

    async def create(self, ref: SandboxRef, spec: SandboxSpec | None = None) -> Folder:
        home = self._home(ref)
        made = not home.is_dir()
        home.mkdir(parents=True, exist_ok=True)
        (home / RESULTS).mkdir(exist_ok=True)
        (home / OUTPUTS).mkdir(exist_ok=True)  # where the model is told the user's files go
        self._labels(ref).parent.mkdir(parents=True, exist_ok=True)
        label = self._labels(ref)  # put in place whole: another worker may be reading it
        part = label.with_suffix(f".{uuid.uuid4().hex}")
        part.write_text(json.dumps(dict(ref.labels)), encoding="utf-8")
        part.replace(label)
        box = Folder(ref, home, self.limits)
        files = spec.files if spec is not None and made else {}
        for path, content in files.items():
            await box.write(path, content.encode() if isinstance(content, str) else content)
        return box

    async def attach(self, ref: SandboxRef) -> Folder:
        box = Folder(ref, self._home(ref), self.limits)
        box._live()
        return box

    async def delete(self, ref: SandboxRef) -> None:
        """Gone at once: the folder moved aside and its label removed with no ``await`` between,
        and only then its files, which takes a while. A conversation's next turn may make the
        folder again meanwhile, at the same path: that one is not this delete's. Nor is one
        whose label no longer says what ``ref``'s did: a turn took it since it was listed (in
        this process or another worker's), so it is left. The files a process that died was
        removing go with the next delete's."""
        held = _read(self._labels(ref))
        if held is not None and not _holds(held, ref.labels):
            log.info("the folder %s is a newer turn's: not deleted", ref.id)
            return
        with contextlib.suppress(FileNotFoundError):  # gone already
            self._home(ref).rename(self.root / f"{GONE}{uuid.uuid4().hex}")
        name = f"{Path(ref.id).name}.json"  # its tenant's folder's, or a flat one's (older)
        for label in (self._labels(ref), *(self.root / LABELS).glob(f"*/{name}")):
            label.unlink(missing_ok=True)
        for left in list(self.root.glob(f"{GONE}*")):
            await asyncio.to_thread(shutil.rmtree, left, ignore_errors=True)

    async def labelled(self, labels: Mapping[str, str]) -> list[SandboxRef]:
        """The folders whose labels hold ``labels``: given a tenant, read in that tenant's
        label folder alone (and the flat ones an older version wrote), never every tenant's."""
        found = []
        tenant = labels.get(TENANT)
        where = "*.json" if tenant is None else f"{_tenant_folder(tenant)}/*.json"
        named = [*(self.root / LABELS).glob(where), *(self.root / LABELS).glob("*.json")]
        for kept in sorted(set(named)):
            held = _read(kept)
            if held is not None and _holds(held, labels):
                found.append(SandboxRef(provider=self.name, id=kept.stem, labels=held))
        return found

    def _home(self, ref: SandboxRef) -> Path:
        return self.root / Path(ref.id).name

    def _labels(self, ref: SandboxRef) -> Path:
        tenant = ref.labels.get(TENANT)
        folder = self.root / LABELS
        if tenant is not None:
            folder /= _tenant_folder(tenant)
        return folder / f"{Path(ref.id).name}.json"


def _read(label: Path) -> dict[str, str] | None:
    """What a folder's label file says; ``None``: there is none, or it was cut short by a
    crash."""
    try:
        held: dict[str, str] = json.loads(label.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("the label of %s was not read: %s", label.stem, type(exc).__name__)
        return None
    return held


def _holds(held: Mapping[str, str], labels: Mapping[str, str]) -> bool:
    return all(held.get(k) == v for k, v in labels.items())


def _tenant_folder(tenant: str) -> str:
    """The folder of a tenant's labels: its id quoted, never a path of its own (``..``, ``/``)."""
    return "t-" + quote(tenant, safe="")


__all__ = ["Folder", "LocalFolders", "default_root"]
