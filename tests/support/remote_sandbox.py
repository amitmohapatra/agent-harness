"""A sandbox someone else provides, as a test double: a remote service the harness reaches only
through the ``SandboxProvider`` calls. Its sandboxes live on the service's own disk (a folder
``root`` of the test's, which nothing in a ``SandboxRef`` names: the harness is never told where
it is), every call is a hop that yields to the event loop first, and the test can take the
service down (``down``: each call raises ``ConnectionError``, as an unreachable host does) or
lose a sandbox behind the harness's back (:meth:`RemoteSandboxes.lose`: it expired there).

What runs a command is ``LocalFolders``' folder (real ``sh -c``, ``/outputs`` and ``/skills``
named as the provider contract says): the double adds the remote boundary, not another shell.
:class:`RemoteSandboxes` has the core only; :class:`PausingRemoteSandboxes` can also pause and
snapshot."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Mapping
from pathlib import Path

from trellis.harness.sandbox.base import ExecResult, SandboxLost, SandboxRef, SandboxSpec
from trellis.harness.sandbox.local import Folder, LocalFolders


class RemoteSandboxes:
    """The service (``name`` ``"remote"``): ``calls`` is every hop, in order, as
    ``(what, sandbox id)``."""

    name = "remote"

    def __init__(self, root: Path) -> None:
        self._disk = LocalFolders(root)
        self.calls: list[tuple[str, str]] = []
        self.commands: list[str] = []
        self.down = False

    async def _hop(self, what: str, ident: str) -> None:
        await asyncio.sleep(0)  # a network call: never done before the loop runs again
        if self.down:
            raise ConnectionError(f"the sandbox service is unreachable ({what} {ident})")
        self.calls.append((what, ident))

    async def create(self, ref: SandboxRef, spec: SandboxSpec) -> RemoteBox:
        await self._hop("create", ref.id)
        return RemoteBox(self, await self._disk.create(ref, spec))

    async def attach(self, ref: SandboxRef) -> RemoteBox:
        await self._hop("attach", ref.id)
        return RemoteBox(self, await self._disk.attach(ref))

    async def delete(self, ref: SandboxRef) -> None:
        await self._hop("delete", ref.id)
        await self._disk.delete(ref)

    async def labelled(self, labels: Mapping[str, str]) -> list[SandboxRef]:
        await self._hop("labelled", ",".join(f"{k}={v}" for k, v in sorted(labels.items())))
        return [
            r.model_copy(update={"provider": self.name}) for r in await self._disk.labelled(labels)
        ]

    def lose(self, ident: str) -> None:
        """The sandbox ``ident`` expired at the service: gone, with nothing said to the harness."""
        shutil.rmtree(self._disk.root / ident, ignore_errors=True)

    def alive(self) -> list[str]:
        """The sandboxes the service holds now."""
        return [
            r.name for r in self._disk.root.iterdir() if r.is_dir() and not r.name.startswith(".")
        ]

    def file(self, ident: str, path: str) -> Path:
        """Where the service keeps ``path`` of the sandbox ``ident`` (for the test's eyes only)."""
        return self._disk.root / ident / path


class PausingRemoteSandboxes(RemoteSandboxes):
    """The same service, that can also pause a sandbox (its commands refused until ``attach``)
    and snapshot one (a copy of its folder, which ``create`` makes a lost one again from)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.paused: set[str] = set()

    async def attach(self, ref: SandboxRef) -> RemoteBox:
        box = await super().attach(ref)
        self.paused.discard(ref.id)
        return box

    async def create(self, ref: SandboxRef, spec: SandboxSpec) -> RemoteBox:
        kept = self._snapshots / (ref.snapshot or "")
        home = self._disk.root / ref.id
        if ref.snapshot is not None and not home.is_dir():
            await self._hop("restore", ref.id)
            if not kept.is_dir():
                raise SandboxLost(f"the snapshot {ref.snapshot} is gone", source="tools")
            await asyncio.to_thread(shutil.copytree, kept, home)
            return RemoteBox(self, Folder(ref, home))
        return await super().create(ref, spec)

    async def delete(self, ref: SandboxRef) -> None:
        await super().delete(ref)
        for kept in self._snapshots.glob(f"{ref.id}@*") if self._snapshots.is_dir() else ():
            shutil.rmtree(kept, ignore_errors=True)

    async def pause(self, ref: SandboxRef) -> None:
        await self._hop("pause", ref.id)
        self.paused.add(ref.id)

    async def snapshot(self, ref: SandboxRef) -> str:
        await self._hop("snapshot", ref.id)
        name = f"{ref.id}@{len(self.calls)}"
        self._snapshots.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copytree, self._disk.root / ref.id, self._snapshots / name)
        return name

    @property
    def _snapshots(self) -> Path:
        return self._disk.root / ".snapshots"


class RemoteBox:
    """One sandbox of the service, attached: each call a hop."""

    def __init__(self, service: RemoteSandboxes, folder: Folder) -> None:
        self._service = service
        self._folder = folder

    @property
    def ref(self) -> SandboxRef:
        return self._folder.ref.model_copy(update={"provider": self._service.name})

    async def exec(
        self,
        command: str,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 - the command's, enforced by the service
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        await self._service._hop("exec", self.ref.id)
        if self.ref.id in getattr(self._service, "paused", ()):
            raise AssertionError(f"a command in the paused sandbox {self.ref.id}")
        self._service.commands.append(command)
        return await self._folder.exec(command, timeout=timeout, env=env)

    async def read(self, path: str) -> bytes:
        await self._service._hop("read", self.ref.id)
        return await self._folder.read(path)

    async def write(self, path: str, data: bytes) -> None:
        await self._service._hop("write", self.ref.id)
        await self._folder.write(path, data)
