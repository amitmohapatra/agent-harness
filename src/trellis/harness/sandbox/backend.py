"""The run's sandbox as a Deep Agents backend — ``ReAct(backend=sandbox())``, or
``create_deep_agent(**sandbox().deep_agent())`` — where the file tools and ``execute`` work.

    agent = h.wrap(ReAct("You analyse data.", "gpt-4o", backend=sandbox()), id="analyst")

Deep Agents' ``BaseSandbox`` gives the tools — ``ls``, ``read_file``, ``write_file``,
``edit_file``, ``delete``, ``glob``, ``grep`` as commands it runs, and ``execute`` — from three
operations, which :class:`SandboxBackend` runs in the run's sandbox (``SandboxSource``, the one
the ``sandbox()`` tools use): a command, a file written, a file read. So the sandbox lives as
its run does, with nothing to call — made at the first call and named in the run's journal,
attached again by a resume on any worker, snapshotted and paused while the run waits for a
person, deleted when the run ends, reaped when its process died (``trellis.harness.sandbox``).
Every call is bounded by the ``call_timeout`` given and what is left of the run's time, and the
tools are governed: ``execute`` and the file tools that change files write (the catalog may
say more), the others read (``ReAct`` declares them; ``middleware.OUTSIDE_STATE``).

The harness runs graphs asynchronously: the synchronous operations raise.

:class:`CodeBackend` is ``ReAct``'s backend when it is given none (``sandbox.default_files``):
its files the graph's state (``JournalBackend``'s), and ``execute`` a command in the working
folder the harness gives the run's agent by itself (``sandbox.code_for``: on this machine, with
no isolation), described in a few words and left out where the deployment switched commands
off (:class:`CodeCard`).
"""

from __future__ import annotations

import asyncio
import math
import posixpath
import shlex
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Final

from deepagents.backends.composite import CompositeBackend
from deepagents.backends.protocol import (
    DeleteResult,
    EditResult,
    ExecuteOffloadResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileOperationError,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    SandboxBackendProtocol,
    WriteResult,
)
from deepagents.backends.sandbox import BaseSandbox
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from trellis.contracts import ConfigurationError, ToolError
from trellis.harness.automatic import JournalBackend
from trellis.harness.runtime import Runtime, current
from trellis.harness.sandbox.base import OUTPUTS_PATH, audited, hint, in_workdir, recorded
from trellis.harness.sandbox.local import Folder
from trellis.harness.tools.base import REMOTE_TIMEOUT_SECONDS
from trellis.harness.tools.results import EXECUTE

#: Deep Agents' tool that writes a whole file.
WRITE_FILE: Final = "write_file"
#: Said by a synchronous operation (a graph run with ``invoke``): the harness runs ``ainvoke``.
ASYNC_ONLY: Final = "the sandbox backend runs in a harness run's graph, asynchronously (ainvoke)"
#: What a command on :class:`CodeBackend` answers in a run with no shell (never offered there).
NO_CODE: Final = "Error: this run has no shell (without=['code'], or switched off)."
#: Whether the run's own folder runs a model's command with Deep Agents' ``LocalShellBackend``:
#: not on Windows, where that library's shell is ``cmd.exe``. There the harness reads the
#: folder with ``sh`` and offers no command without one (``sandbox.default_sandbox``), tells
#: the model ``sh -c`` (``sandbox.CODE``) and names its paths for ``sh`` (``Folder.placed``):
#: the command runs in that ``sh`` too (``LocalFolders.exec``).
LIBRARY_SHELL: Final = sys.platform != "win32"


class SandboxBackend(BaseSandbox):
    """Deep Agents' ``BaseSandbox`` on the run's sandbox (``source``: ``SandboxSource``, its
    provider and spec), each command at most ``call_timeout`` seconds."""

    #: the run's own sandbox: a file written here is its scratch work, announced rather than
    #: asked (``middleware.in_sandbox``), as its commands are
    trellis_sandbox = True

    def __init__(self, source: Any, *, call_timeout: float = REMOTE_TIMEOUT_SECONDS) -> None:
        if call_timeout <= 0:
            raise ConfigurationError("call_timeout is a number of seconds over 0")
        self.source = source
        self.call_timeout = call_timeout

    @property
    def id(self) -> str:
        runtime = current()
        recorded = runtime.replay.journal.sandbox if runtime is not None else None
        return str((recorded or {}).get("id") or "trellis-sandbox")

    # ------------------------------------------------------------------ the three operations
    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,  # noqa: ASYNC109 - the command's, killed past it
    ) -> ExecuteResponse:
        runtime = _running(self)
        box = await self.source.opened(runtime, changes=True)
        await self.source.with_results(runtime, box)  # the results the run keeps, there too
        await self.source.with_files(runtime, box)  # and the files its chat kept
        await self.source.with_skills(runtime, box, command)  # and the skills it read
        bounds = [s for s in (timeout, self.call_timeout, runtime.remaining()) if s is not None]
        result = await audited(box, command, timeout=min(bounds))
        source = self.source
        why = hint(
            result.exit_code, result.stderr, source.spec, result.limit, offline=source.offline
        )
        output = "\n".join(part for part in (result.stdout, result.stderr, why) if part)
        return ExecuteResponse(output=output, exit_code=result.exit_code)

    async def aexecute_with_offload(
        self,
        command: str,
        capture_path: str,
        *,
        max_inline_bytes: int,
        max_capture_bytes: int | None = None,
        timeout: int | None = None,  # noqa: ASYNC109 - the command's, killed past it
    ) -> ExecuteOffloadResult:
        """The model's own command: Deep Agents' ``execute`` tool runs it here, and its file
        tools' commands in :meth:`aexecute`. Told with its result what the user gets of what
        it wrote (``SandboxSource.outputs_said``) — which a file tool's parsed output must
        not carry."""
        runtime = _running(self)
        box = await self.source.opened(runtime, changes=True)
        await self.source.seen(runtime, box)
        ran = await super().aexecute_with_offload(
            command,
            capture_path,
            max_inline_bytes=max_inline_bytes,
            max_capture_bytes=max_capture_bytes,
            timeout=timeout,
        )
        await _told(self.source, runtime, box, command, ran.response)
        return ran

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        runtime = _running(self)
        box = await self.source.opened(runtime, changes=True)
        done = []
        for path, data in files:
            try:
                await box.write(in_workdir(path), data)
            except ToolError as exc:
                done.append(FileUploadResponse(path=path, error=_error_of(exc)))
            else:
                done.append(FileUploadResponse(path=path))
        return done

    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        runtime = _running(self)
        box = await self.source.opened(runtime)
        found = []
        for path in paths:
            try:
                content = await box.read(in_workdir(path))
            except ToolError as exc:
                found.append(FileDownloadResponse(path=path, error=_error_of(exc)))
            else:
                found.append(FileDownloadResponse(path=path, content=content))
        return found

    # ------------------------------------------------------------------ paths as the box has them
    async def _placed(self, path: str) -> str:
        """``path`` as the run's sandbox has it, where that differs: a local folder's
        ``/outputs`` and kept results (:meth:`Folder.placed`). The file tools below run as
        commands that carry their path encoded, out of reach of the folder's reading of a
        command's text; elsewhere those paths are the sandbox's own (``sandbox.base``)."""
        box = await self.source.opened(_running(self))
        return box.placed(path) if isinstance(box, Folder) else path

    async def als(self, path: str) -> LsResult:
        placed = await self._placed(path)
        return _named(await super().als(placed), placed, path)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        placed = await self._placed(file_path)
        return _named(await super().aread(placed, offset, limit), placed, file_path)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        placed = await self._placed(file_path)
        return _named(await super().awrite(placed, content), placed, file_path)

    async def aedit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        placed = await self._placed(file_path)
        edited = await super().aedit(placed, old_string, new_string, replace_all)
        return _named(edited, placed, file_path)

    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        if path is None:
            return await super().aglob(pattern)
        placed = await self._placed(path)
        return _named(await super().aglob(pattern, placed), placed, path)

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        if path is None:
            return await super().agrep(pattern, glob=glob, max_count=max_count)
        placed = await self._placed(path)
        found = await super().agrep(pattern, placed, glob, max_count=max_count)
        return _named(found, placed, path)

    async def adelete(self, file_path: str) -> DeleteResult:
        """Deep Agents' ``delete``, its own two commands awaited: its ``adelete`` runs the
        synchronous one in a thread, which this backend refuses (the model was told the delete
        failed, whatever the path)."""
        placed = await self._placed(file_path)
        quoted = shlex.quote(placed)
        exists = await self.aexecute(f"test -e {quoted} || test -L {quoted}")
        if exists.exit_code is not None and exists.exit_code != 0:
            return DeleteResult(error=f"Error: '{file_path}' not found")
        removed = await self.aexecute(f"rm -rf {quoted}")
        if removed.exit_code == 0:
            return DeleteResult(path=file_path)
        why = removed.output.strip().replace(placed, file_path) or "unknown error"
        return DeleteResult(error=f"Error deleting file '{file_path}': {why}")

    # ------------------------------------------------------------------ synchronous: none
    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        raise ConfigurationError(ASYNC_ONLY)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        raise ConfigurationError(ASYNC_ONLY)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        raise ConfigurationError(ASYNC_ONLY)


class CodeBackend(JournalBackend, SandboxBackendProtocol):
    """``ReAct``'s backend when it is given none (``sandbox.default_files``): its files the
    graph's state, as ``JournalBackend``'s (the lean graph and its long-task files unchanged),
    and Deep Agents' ``execute`` a command in the run's working folder — the one the harness
    gives the run's agent by itself (``Agent.code``, ``sandbox.code_of``), made at its first
    command and told what the user gets of the files it wrote —, run there by Deep Agents' own
    ``LocalShellBackend`` (:func:`_own_shell`): the library's shell from end to end — on
    Windows, the folder's ``sh`` (:data:`LIBRARY_SHELL`). Where the
    deployment switched commands off, ``execute`` is not offered (:class:`CodeCard`); a call
    there all the same answers :data:`NO_CODE`."""

    #: what ``LangGraphAdapter.code`` reads (``adapters.base.DEFAULT_CODE``), with no import
    trellis_default_code = True

    @property
    def id(self) -> str:
        return "trellis-code"

    def routed(self) -> Any:
        """This backend as Deep Agents' own ``CompositeBackend``: its files the graph's state,
        but for the paths of the working folder its ``execute`` runs in, each routed there
        (:func:`folder_routes`) — so one path names one file for its file tools and its
        commands."""
        return CompositeBackend(self, folder_routes())

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        raise ConfigurationError(ASYNC_ONLY)

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,  # noqa: ASYNC109 - the command's, killed past it
    ) -> ExecuteResponse:
        from trellis.harness.sandbox import code_of  # noqa: PLC0415 - it imports this

        runtime = current()
        code = code_of(runtime)
        if runtime is None or code is None:
            return ExecuteResponse(output=NO_CODE, exit_code=126)
        box = await code.opened(runtime, changes=True)
        await code.seen(runtime, box)
        if isinstance(box, Folder) and LIBRARY_SHELL:  # the harness's default: the library's
            await code.with_results(runtime, box)  # the results the run keeps, there too
            await code.with_files(runtime, box)  # and the files its chat kept
            await code.with_skills(runtime, box, command)  # and the skills it read
            bounds = [s for s in (timeout, code.call_timeout, runtime.remaining()) if s is not None]
            ran = await _own_shell(box, command, min(bounds))
        else:  # a sandbox given as the default (a test's, a deployment's later), or the run's
            # folder on Windows (its ``sh``: :data:`LIBRARY_SHELL`): the sandbox's own way
            ran = await SandboxBackend(code, call_timeout=code.call_timeout).aexecute(
                command, timeout=timeout
            )
        return await _told(code, runtime, box, command, ran)


class Elsewhere(ToolError):
    """A path :class:`FolderRoute` does not keep: past the run's own working folder, or in a run
    with no folder (no code). Answered as Deep Agents answers a file tool's error, saying where
    to write; nothing is stored elsewhere."""


class FolderRoute(SandboxBackend):
    """A route of Deep Agents' own ``CompositeBackend`` (:meth:`CodeBackend.routed`) to the working
    folder :class:`CodeBackend`'s ``execute`` runs in (``sandbox.code_of``): Deep Agents'
    ``BaseSandbox`` there, so a path in that folder names one file for the file tools and the
    commands. The composite hands it each path without the route's ``prefix``, put back here. A
    path past the run's own folder (another run's) is refused (:class:`Elsewhere`); one listed
    before the folder is made, or from the root of every run's folder, lists nothing."""

    #: the shell's own folder: Deep Agents' list of the routes its shell cannot reach leaves
    #: it out (``middleware._skills_in_shell``), read with no import of it
    trellis_folder = True

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix.rstrip("/")

    @property
    def source(self) -> Any:  # type: ignore[override] - the run's, read per call
        from trellis.harness.sandbox import code_of  # noqa: PLC0415 - it imports this

        code = code_of(current())
        if code is None:
            raise Elsewhere(NO_CODE, source="tools")
        return code

    @property
    def call_timeout(self) -> float:  # type: ignore[override] - the run's code's
        return float(self.source.call_timeout)

    async def _placed(self, path: str) -> str:
        named = f"{self.prefix}{path}"
        box = await self.source.opened(_running(self))
        if not isinstance(box, Folder):
            return named
        placed, home = posixpath.normpath(box.placed(named)), box.home.as_posix()
        if placed != home and not placed.startswith(f"{home}/"):
            raise Elsewhere(
                f"Error: {named} is not in this run's working folder: write in {home}/",
                source="tools",
            )
        return f"{placed}/" if named.endswith("/") else placed  # its listing named as asked

    async def _answered[R](self, kind: Callable[..., R], result: Awaitable[R], path: str) -> R:
        """``result`` of the file tool given ``path`` (the composite's, without the route's
        prefix), its error naming the path as the model did; a path this route does not keep
        (:class:`Elsewhere`) answered as a ``kind`` error."""
        try:
            done = await result
        except Elsewhere as exc:
            return kind(error=str(exc))
        error = getattr(done, "error", None)
        if error:
            done.error = error.replace(f"'{path}'", f"'{self.prefix}{path}'")  # type: ignore[attr-defined]
        return done

    def _unmade(self, path: str) -> bool:
        """Whether listing ``path`` finds nothing of the run: its folder is not made yet, or
        ``path`` is the root of every run's folder (this route's, unless it is ``/outputs``)."""
        runtime = current()
        made = runtime is not None and runtime.replay.journal.sandbox is not None
        return not made or (path == "/" and self.prefix != OUTPUTS_PATH)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return await self._answered(ReadResult, super().aread(file_path, offset, limit), file_path)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return await self._answered(WriteResult, super().awrite(file_path, content), file_path)

    async def aedit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        edited = super().aedit(file_path, old_string, new_string, replace_all)
        return await self._answered(EditResult, edited, file_path)

    async def adelete(self, file_path: str) -> DeleteResult:
        return await self._answered(DeleteResult, super().adelete(file_path), file_path)

    async def als(self, path: str) -> LsResult:
        if self._unmade(path):
            return LsResult(entries=[])
        return await self._answered(LsResult, super().als(path), path)

    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        where = path or "/"
        if self._unmade(where):
            return GlobResult(matches=[])
        return await self._answered(GlobResult, super().aglob(pattern, where), where)

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        where = path or "/"
        if self._unmade(where):
            return GrepResult(matches=[])
        found = super().agrep(pattern, where, glob, max_count=max_count)
        return await self._answered(GrepResult, found, where)


def folder_routes() -> dict[str, Any]:
    """Deep Agents ``CompositeBackend`` routes of the paths of the working folder
    :class:`CodeBackend`'s ``execute`` runs in, each there (:class:`FolderRoute`):
    ``/outputs/`` (a relative ``outputs/`` is one), and the folder's whole path where its
    provider keeps the runs' folders under a root of this machine (``local.LocalFolders``)."""
    from trellis.harness.sandbox import default_sandbox  # noqa: PLC0415 - it imports this

    source = default_sandbox()
    root = getattr(source.provider_for(), "root", None) if source is not None else None
    prefixes = [OUTPUTS_PATH, *([Path(root).as_posix()] if root is not None else [])]
    return {f"{p}/": FolderRoute(p) for p in prefixes}


async def _own_shell(box: Folder, command: str, seconds: float) -> ExecuteResponse:
    """``command`` run by Deep Agents' own ``LocalShellBackend`` in the run's folder — the
    library's shell, as the library runs it: on this machine, with the service's environment,
    its output and time limit the library's —, and audited as every command is
    (``base.recorded``)."""
    from deepagents.backends import LocalShellBackend  # noqa: PLC0415 - only where it runs

    shell = LocalShellBackend(root_dir=box.home, virtual_mode=True, inherit_env=True)
    started = time.monotonic()
    ran = await asyncio.to_thread(
        shell.execute, box.placed(command), timeout=max(1, math.ceil(seconds))
    )
    recorded(box, command, ran.exit_code, started, None)
    return ran


async def _told(
    source: Any, runtime: Runtime, box: Any, command: str, response: ExecuteResponse
) -> ExecuteResponse:
    """``response`` to the model's own ``command`` told what the user gets of what it wrote
    (``SandboxSource.outputs_said``), after its output."""
    said = await source.outputs_said(runtime, box, command)
    if said:
        response.output = "\n".join(part for part in (response.output, said) if part)
    return response


class CodeCard(AgentMiddleware):
    """``ReAct`` on :class:`CodeBackend`: Deep Agents' ``execute`` described in a few words
    (``sandbox.CODE``, with the run's sandbox's own timeout, in place of its own), and left
    out where the run has none (``without=["code"]``, a deployment that says ``deny``:
    ``sandbox.code_of``) — in the graph and in each of its helpers."""

    #: given to the graph's helpers too (``react._carded``)
    helpers = True

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        from trellis.harness.sandbox import code_of  # noqa: PLC0415 - it imports this

        code = code_of(current())
        said = "" if code is None else code.code_said
        tools = [_described(t, said) for t in request.tools if code is not None or not _executes(t)]
        return await handler(request.override(tools=tools))


def _executes(tool: Any) -> bool:
    return isinstance(tool, BaseTool) and tool.name == EXECUTE


def _described(tool: Any, description: str) -> Any:
    """``tool`` described so, when it is ``execute``; any other as it is."""
    return tool.model_copy(update={"description": description}) if _executes(tool) else tool


class SandboxCard(AgentMiddleware):
    """``ReAct(backend=sandbox())``: Deep Agents' ``execute`` described with where the user's
    files go (``sandbox.OUTPUTS``) and the sandbox's environment card (``SandboxSource.card``:
    its Python and installed distributions), so the model's first script uses what is there.
    Deep Agents' ``custom_tool_descriptions`` is fixed when the graph is built, before the card
    can be read; this sets it on each request."""

    def __init__(self, source: Any) -> None:
        super().__init__()
        self.source = source

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        from trellis.harness.sandbox import DELIVERS, STARTS  # noqa: PLC0415 - imports this

        card = await self.source.card()  # "": not read (no daemon), only where outputs go
        said = f"\n\n{DELIVERS} {STARTS}" + (f" {card}" if card else "")
        tools = [
            t.model_copy(update={"description": t.description + said})
            if isinstance(t, BaseTool) and t.name == EXECUTE
            else t
            for t in request.tools
        ]
        return await handler(request.override(tools=tools))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """A file the model wrote with ``write_file`` is told, as its command is
        (``SandboxBackend.aexecute_with_offload``), what the user gets of it: nothing, unless
        it is directly in the kept folder."""
        runtime = current()
        if runtime is None or request.tool_call["name"] != WRITE_FILE:
            return await handler(request)
        box = await self.source.opened(runtime, changes=True)
        await self.source.seen(runtime, box)
        result = await handler(request)
        if not isinstance(result, ToolMessage) or result.status == "error":
            return result
        path = str(request.tool_call["args"].get("file_path", ""))
        said = await self.source.written_said(runtime, box, path)
        return (
            result.model_copy(update={"content": f"{result.content}\n{said}"}) if said else result
        )


def _running(backend: SandboxBackend) -> Runtime:
    """The run calling the backend, with the backend's sandbox among its sources (so its end,
    and its pause, find it: ``sandbox.ended``, ``sandbox.paused``)."""
    runtime = current()
    if runtime is None:
        raise ConfigurationError(
            "the sandbox backend works inside a harness run: wrap the agent (h.wrap) and run it"
        )
    if backend.source not in runtime.added:
        runtime.added.append(backend.source)
    return runtime


def _named[R: (LsResult, ReadResult, WriteResult, EditResult, GlobResult, GrepResult)](
    result: R, placed: str, named: str
) -> R:
    """``result`` of a file tool given ``placed`` with that path named as the model named it
    (``named``): in its error, its path, and each path it found."""
    if placed == named:
        return result

    def back(path: str) -> str:
        return named + path.removeprefix(placed) if path.startswith(placed) else path

    if result.error:
        result.error = result.error.replace(placed, named)
    if isinstance(result, (WriteResult, EditResult)) and result.path:
        result.path = back(result.path)
    found = getattr(result, "entries", None) or getattr(result, "matches", None) or []
    for each in found:
        each["path"] = back(each["path"])
    return result


def _error_of(exc: ToolError) -> FileOperationError:
    """A sandbox's file error as Deep Agents names it."""
    text = str(exc).lower()
    if "no file" in text or "not find" in text or "no such" in text:
        return "file_not_found"
    if "directory" in text:
        return "is_directory"
    if "permission" in text or "denied" in text:
        return "permission_denied"
    return "invalid_path"


__all__ = [
    "CodeBackend",
    "CodeCard",
    "Elsewhere",
    "FolderRoute",
    "JournalBackend",
    "SandboxBackend",
    "SandboxCard",
]
