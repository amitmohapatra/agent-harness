"""A sandbox provider in process, as the harness drives one: each sandbox a dict of files, its
commands scripted — ``echo <text>`` prints it, ``cat <path>`` a file, ``[ -f <path> ]`` tests one, ``sleep <seconds>`` waits
(and is killed past its time), ``false`` exits 1, ``exits <code> <stderr>`` exits so, ``crash`` kills the worker (:attr:`FakeSandboxes.crash`) — and
everything the provider was asked to do, in order. :class:`FakeSandboxes` has the core only; :class:`PausingSandboxes` can also
snapshot and pause."""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field

from trellis.harness.sandbox import (
    LIST_OUTPUTS,
    OUTPUTS,
    OUTPUTS_NOW,
    PROBE,
    PROBE_LABEL,
    SIZE_OF,
    SIZES_OF,
    ExecResult,
    SandboxLost,
    SandboxRef,
    SandboxSpec,
)
from trellis.harness.sandbox.base import OUTPUTS_PATH, NoSuchFile

#: The fake sandbox's working directory: a path under it and a relative one name one file.
WORKDIR = "/workspace"


def placed(path: str) -> str:
    """``path`` as a command of the sandbox finds it: one in ``OUTPUTS_PATH`` is in the working
    directory's outputs folder, as every provider makes it (``sandbox.base``'s contract)."""
    if path == OUTPUTS_PATH or path.startswith(f"{OUTPUTS_PATH}/"):
        return f"{WORKDIR}{path}"
    return path


#: What the command that sizes the file it names starts and ends with (``SIZE_OF``).
SIZE_HEAD, SIZE_TAIL = SIZE_OF.split("{path}")
#: The same of the one that sizes several (``SIZES_OF``).
SIZES_HEAD, SIZES_TAIL = SIZES_OF.split("{paths}")


@dataclass
class Box:
    """One sandbox's state."""

    labels: dict[str, str]
    files: dict[str, bytes] = field(default_factory=dict)
    paused: bool = False


class FakeSandboxes:
    name = "fake"

    def __init__(self) -> None:
        self.boxes: dict[str, Box] = {}
        #: what was asked, in order: ("create" | "adopt" | "attach" | "delete" | ..., id)
        self.calls: list[tuple[str, str]] = []
        self.commands: list[str] = []
        self.killed: list[str] = []
        #: how the worker dies: raised by the command ``crash``, and once right after a create
        #: made its sandbox when ``crash_after_create``
        self.crash: BaseException = SystemExit("the worker died")
        self.crash_after_create = False
        #: the sandboxes made only to read the environment card (``PROBE``), apart from the
        #: runs': ("create" | "delete", id); and what the probe prints there
        self.probes: list[tuple[str, str]] = []
        self.environment = "3.12.7\nnumpy==2.1.0 openpyxl==3.1.5"
        #: how often a run's outputs were listed (``LIST_OUTPUTS``), apart from ``commands``
        self.listed = 0
        #: how often a command naming outputs asked what the folder holds (``OUTPUTS_NOW``)
        self.asked = 0
        #: every path a file was written at, in any of its sandboxes
        self.written: set[str] = set()
        #: what was written last at each of them (kept once its sandbox is deleted)
        self.contents: dict[str, bytes] = {}

    async def create(self, ref: SandboxRef, spec: SandboxSpec) -> FakeBox:
        if PROBE_LABEL in ref.labels:
            self.probes.append(("create", ref.id))
            self.boxes[ref.id] = Box(dict(ref.labels))
            return FakeBox(self, ref)
        if ref.id in self.boxes:
            self.calls.append(("adopt", ref.id))
        else:
            self.calls.append(("create", ref.id))
            box = self.boxes[ref.id] = Box(dict(ref.labels))
            box.files.update(
                {p: c.encode() if isinstance(c, str) else c for p, c in spec.files.items()}
            )
        if self.crash_after_create:
            self.crash_after_create = False
            raise self.crash
        return FakeBox(self, ref)

    async def attach(self, ref: SandboxRef) -> FakeBox:
        self.calls.append(("attach", ref.id))
        self.live(ref).paused = False
        return FakeBox(self, ref)

    async def delete(self, ref: SandboxRef) -> None:
        if PROBE_LABEL in ref.labels:
            self.probes.append(("delete", ref.id))
        else:
            self.calls.append(("delete", ref.id))
        self.boxes.pop(ref.id, None)

    async def labelled(self, labels: Mapping[str, str]) -> list[SandboxRef]:
        return [
            SandboxRef(provider=self.name, id=name, labels=box.labels)
            for name, box in self.boxes.items()
            if all(box.labels.get(k) == v for k, v in labels.items())
        ]

    def live(self, ref: SandboxRef) -> Box:
        box = self.boxes.get(ref.id)
        if box is None:
            raise SandboxLost(f"the sandbox {ref.id} is gone", source="tools")
        return box

    def made(self) -> list[str]:
        """The sandboxes actually created."""
        return [name for call, name in self.calls if call == "create"]


class PausingSandboxes(FakeSandboxes):
    """The same, with snapshots (a copy of the files) and pauses."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: dict[str, dict[str, bytes]] = {}

    async def create(self, ref: SandboxRef, spec: SandboxSpec) -> FakeBox:
        if ref.snapshot is not None and ref.id not in self.boxes:
            self.calls.append(("restore", ref.id))
            box = self.boxes[ref.id] = Box(dict(ref.labels))
            box.files.update(self.snapshots[ref.snapshot])
            return FakeBox(self, ref)
        return await super().create(ref, spec)

    async def delete(self, ref: SandboxRef) -> None:
        await super().delete(ref)
        for name in [s for s in self.snapshots if s.startswith(f"{ref.id}@")]:
            del self.snapshots[name]

    async def snapshot(self, ref: SandboxRef) -> str:
        self.calls.append(("snapshot", ref.id))
        name = f"{ref.id}@{len(self.snapshots)}"
        self.snapshots[name] = dict(self.live(ref).files)
        return name

    async def pause(self, ref: SandboxRef) -> None:
        self.calls.append(("pause", ref.id))
        self.live(ref).paused = True


class FakeBox:
    def __init__(self, provider: FakeSandboxes, ref: SandboxRef) -> None:
        self.provider = provider
        self.ref = ref

    async def exec(  # noqa: PLR0911 - each command the harness asks of a sandbox
        self,
        command: str,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 - the command's
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        box = self.provider.live(self.ref)
        assert not box.paused, "a command in a paused sandbox"
        if command == PROBE:
            return ExecResult(exit_code=0, stdout=self.provider.environment)
        if command in (LIST_OUTPUTS, OUTPUTS_NOW):  # outputs/'s own files, then all the others
            now = command == OUTPUTS_NOW  # its working directory first, the files in it last
            self.provider.listed += not now
            self.provider.asked += now
            here = {p.removeprefix(f"{WORKDIR}/"): c for p, c in box.files.items()}
            prefix = f"{OUTPUTS}/"
            found = {  # at any depth, hidden folders out
                p.removeprefix(prefix): c
                for p, c in here.items()
                if p.startswith(prefix)
                and not any(part.startswith(".") for part in p.split("/")[:-1])
            }
            listed = "".join(f"{len(c)} {n}\n" for n, c in found.items())
            if not now:
                return ExecResult(exit_code=0, stdout=listed)
            beside = "".join(  # every file but those in outputs/, hidden folders out
                f"{p}\n"
                for p in here
                if not p.startswith("/")  # under the working directory only
                and not p.startswith(prefix)
                and not any(part.startswith(".") for part in p.split("/")[:-1])
            )
            return ExecResult(exit_code=0, stdout=f"{WORKDIR}\n{listed}\n{beside}")
        if command.startswith(SIZES_HEAD) and command.endswith(SIZES_TAIL):  # the files named
            asked = shlex.split(command.removeprefix(SIZES_HEAD).removesuffix(SIZES_TAIL))
            sizes = [(n, box.files.get(p)) for n, p in enumerate(asked)]
            listed = "".join(f"{n} {len(c)}\n" for n, c in sizes if c is not None)
            return ExecResult(exit_code=0, stdout=listed)
        if command.startswith(SIZE_HEAD) and command.endswith(SIZE_TAIL):  # the file named
            [asked] = shlex.split(command.removeprefix(SIZE_HEAD).removesuffix(SIZE_TAIL))
            found = box.files.get(asked.removeprefix(f"{WORKDIR}/"))
            return ExecResult(exit_code=0, stdout="" if found is None else f"{len(found)}\n")
        self.provider.commands.append(command)
        if command == "crash":
            raise self.provider.crash
        try:
            async with asyncio.timeout(timeout):
                if command.startswith("sleep "):
                    await asyncio.sleep(float(command.split()[1]))
        except BaseException:
            self.provider.killed.append(command)
            raise
        if command.startswith("exits "):
            _, code, stderr = command.split(" ", 2)
            return ExecResult(exit_code=int(code), stderr=stderr)
        said = command.removeprefix("echo ") if command.startswith("echo ") else ""
        if command.startswith("touch "):
            for path in command.removeprefix("touch ").split():
                box.files.setdefault(placed(path).removeprefix(f"{WORKDIR}/"), b"")
        if command.startswith("cat "):
            said = (await self.read(command.removeprefix("cat "))).decode()
        extra = "".join(f" {k}={v}" for k, v in (env or {}).items())
        failed = command == "false" or not _holds(box, command)
        return ExecResult(exit_code=1 if failed else 0, stdout=said + extra)

    async def read(self, path: str) -> bytes:
        found = self.provider.live(self.ref).files.get(path.removeprefix(f"{WORKDIR}/"))
        if found is None:
            raise NoSuchFile(f"there is no file {path} in the sandbox", source="tools")
        return found

    async def write(self, path: str, data: bytes) -> None:
        self.provider.live(self.ref).files[path.removeprefix(f"{WORKDIR}/")] = data
        self.provider.written.add(path)
        self.provider.contents[path] = data


def _holds(box: Box, command: str) -> bool:
    """Whether ``command`` — a test of a file (``[ -f <path> ]``) — finds it; any other: true."""
    if not (command.startswith("[ -f ") and command.endswith(" ]")):
        return True
    [asked] = shlex.split(command.removeprefix("[ -f ").removesuffix(" ]"))
    return asked.removeprefix(f"{WORKDIR}/") in box.files
