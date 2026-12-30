"""The AG-UI chat surface: ``agent.serve_chat(app)``.

* ``POST {path}/run`` — run the agent for a thread (or answer the interrupt a paused run of
  it waits on, with a ``resume`` entry) and stream its AG-UI events as SSE. The run executes
  in the background: a client that goes away does not stop it. The user message's file parts
  (AG-UI 1.0 media parts whose ``source`` is ``{"type": "file", "value": <document id>}``, a
  document uploaded to the memory service) are the run's ``document_ids``: each must be one
  the memory service lets the caller read.
* ``GET {path}/runs/{run_id}/events`` — reconnect: the run's events after ``Last-Event-ID``
  (or ``?after=``), then live until it finishes. A run this process did not serve is read
  from agent-runs' event log when ``RUNS_URL`` is set (its ids are then the log's positions):
  any replica serves any run.
* ``GET {path}/threads/{thread_id}/events`` — the caller's chat thread: every run of it, the
  runs its schedules fire included, live and after ``Last-Event-ID`` (``threads.py``), so a
  scheduled reply shows while the chat is open.
* ``POST {path}/runs/{run_id}/cancel`` — stop the run, whatever it is doing (``agent.cancel``):
  it ends ``CANCELLED`` and its stream with ``RUN_FINISHED``. Only the run's own user.
* ``GET {path}/runs/{run_id}/artifacts/{artifact_id}`` — data the interrupt a paused run
  waits on carries by reference (``payload_ref``: a large ``ask`` table or diff), read from
  agent-runs. Only the run's own user.
* ``GET {path}/runs/{run_id}/files/{name}`` — a file the run kept for its user (its ``file``
  event names it): a redirect to a link the store signs for :data:`~trellis.harness.files.
  LINK_SECONDS` (GCS, S3, Azure), else its bytes streamed. Only the run's own user.
* ``GET {path}/runs/{run_id}/results/{ref}/tables`` — the tables of a result the run stored
  by reference (``ref``: a ``TOOL_CALL_RESULT``'s ``artifacts``, a data reference's), and
  ``.../tables/{table}`` a page of one: ``columns``, ``where`` (``col:op:value``, repeated),
  ``search``, ``sort`` (``col``, ``-col``), ``group`` and ``sum``, ``limit`` (at most
  ``query_result``'s), ``cursor``. Only the run's own user.

Identity is the deployment's, read as ``serve_a2a`` reads it: the trusted header the platform's
authenticating edge sets, ``X-Trellis-Identity: {"tenant_id": ..., "user_id": ...}`` (its
tenant, when it names one, the one ``TRELLIS_API_KEY`` speaks for); a request without it is
``401``. A deployment that authenticates some other way passes ``identity(request) -> user``.
The tenant is always the one ``TRELLIS_API_KEY`` speaks for. Nothing the client sends in the
body (``forwardedProps``...) decides who is calling.

The routes are in the app's OpenAPI document (tag ``agui``): the streams as
``text/event-stream``, every refusal as an RFC 9457 problem document (``code``, ``detail``).
Each run's events are buffered in this process (``hub.py``); with agent-runs (``RUNS_URL``)
they are also in the run's log there, so a reconnect that reaches another replica reads them
from it — past the event its ``Last-Event-ID`` names: an event's id is where it is in the run's
log (its attempt and sequence: ``hub.number_of``), the same on every replica, so a failover
neither repeats nor skips one. Without agent-runs a reconnect must reach the replica that
served the run (sticky sessions).

A start or resume agent-runs refuses for the tenant's rate limit, after its SDK's retries, is
``429`` (``RATE_LIMIT``) with ``Retry-After``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import json
import logging
import math
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from importlib import metadata
from typing import TYPE_CHECKING, Any, Final, cast

from fastapi import APIRouter, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.datastructures import QueryParams

from trellis.contracts import (
    ConfigurationError,
    Interrupt,
    InterruptDecision,
    InterruptReason,
    RunEvent,
    RunEventType,
    RunRecord,
    RunStatus,
    ToolError,
    safe_id,
)
from trellis.harness import pipeline
from trellis.harness.agent import Throttled
from trellis.harness.agui.activity import Activity
from trellis.harness.agui.events import (
    AGUIEvent,
    AGUIEventType,
    CallInput,
    InputMessage,
    Outcome,
    OutcomeType,
    Resume,
    ResumeStatus,
    RunAgentInput,
)
from trellis.harness.agui.hub import Hub, RunBuffer, number_of
from trellis.harness.agui.sse import MEDIA_TYPE, encode
from trellis.harness.agui.threads import Threads, _reply
from trellis.harness.agui.translate import translate
from trellis.harness.bounded import LRU
from trellis.harness.conversation import Mode
from trellis.harness.events import DECISION, NOTICE
from trellis.harness.files import StoredFile, scope
from trellis.harness.frontend import FRONTEND_TOOL, Frontend
from trellis.harness.history import from_client
from trellis.harness.identity import IDENTITY_HEADER, IdentityRefused, run_user, trusted_user
from trellis.harness.identity import Identity as RunIdentity
from trellis.harness.journal import EngineChanged
from trellis.harness.result import Result
from trellis.harness.runlog import event_log
from trellis.harness.runtime import answers, run_of
from trellis.harness.schedules import zone_of
from trellis.harness.tools import actions, shown
from trellis.harness.views import BadPage, Outline, TablePage
from trellis.memory.errors import AuthorizationError, NotFoundError
from trellis.runs import ConflictError

if TYPE_CHECKING:
    from trellis.harness.agent import Agent
    from trellis.harness.runs import RunStore
    from trellis.harness.tools.query import Source

log = logging.getLogger("trellis.agui")

Identity = Callable[[Request], str | Awaitable[str]]
#: ``RUN_ERROR`` codes the surface itself emits.
BAD_RESUME: Final = "BAD_RESUME"
RUN_ABORTED: Final = "RUN_ABORTED"
#: The longest a followed run's stream (``_launch``) waits, once the run's event log said its
#: attempt ended, for the run store to say so too: agent-runs' log takes an attempt's last
#: events before the store its pause or end, and a client answers what the stream says at once.
SETTLE_SECONDS: Final = 5.0
#: How often the run store is read meanwhile.
SETTLE_PAUSE: Final = 0.02
#: The reason a run cancelled through the surface keeps.
CANCELLED_BY_USER: Final = "cancelled by the user"
#: The platform's problem code of each refusal the surface answers.
PROBLEM_CODES: Final = {
    400: "BAD_REQUEST",
    401: "AUTHENTICATION",
    404: "NOT_FOUND",
    409: "CONFLICT",
    422: "VALIDATION",
    429: "RATE_LIMIT",
    503: "UNAVAILABLE",
}
PROBLEM_MEDIA_TYPE: Final = "application/problem+json"
#: The most characters of a whole result one response of the results route carries: a few MB
#: of JSON at most, so a result of any size is read a part at a time, never sent at once.
WHOLE_CHARS: Final = 1_000_000
#: What the tables routes answer of a result the model read whole: no table was kept of it,
#: and the whole-result route serves it (a 404 all the same: nothing to page).
NO_TABLES: Final = (
    "the result {ref} of run {run} has no tables: the model read it whole, so none was kept "
    "(GET .../runs/{run}/results/{ref} serves it)"
)
#: The kept files a browser is given to show where they are (a picture a run drew): any other
#: is a download.
SHOWN: Final = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
#: What the surface tells an app's OpenAPI document about itself.
TAG: Final = {
    "name": "agui",
    "description": "AG-UI chat surface (serve_chat): run an agent for a thread and stream its "
    "AG-UI events as server-sent events, reconnect to a run, read interrupt artifacts. Run "
    "events are buffered per process: with several replicas, keep a thread on one (sticky "
    "sessions).",
    "externalDocs": {"description": "AG-UI protocol", "url": "https://docs.ag-ui.com"},
}


class Problem(BaseModel):
    """A refusal, as an RFC 9457 problem document (the platform's shape)."""

    type: str
    title: str
    status: int
    detail: str
    instance: str
    code: str
    retryable: bool = False


class EventStream(StreamingResponse):
    """A stream of AG-UI events as server-sent events."""

    media_type = MEDIA_TYPE


_SSE_DOC: Final = {
    "description": "AG-UI events as server-sent events: one `data:` JSON event per message, "
    "each with an `id:` numbered per run (send it back as `Last-Event-ID` to reconnect), "
    "ending with RUN_FINISHED or RUN_ERROR.",
    "content": {MEDIA_TYPE: {"schema": {"type": "string"}}},
}


def _refusals(*statuses: int) -> dict[int | str, dict[str, Any]]:
    why = {
        401: f"no trusted identity: the {IDENTITY_HEADER} header is missing or refused (or "
        "the deployment's identity(request) named nobody)",
        404: "no such run, interrupt, artifact, attached document or call for this caller",
        409: "a resume that cannot be read as a decision, that the run refuses, or of a "
        "question assigned to someone else (BAD_RESUME)",
        422: "a runId that is not a fresh identifier, or a file part not attached by its "
        "document id, or an action whose event or arguments do not fit (a problem document), "
        "or a body that is not a RunAgentInput (FastAPI's validation error)",
        429: "agent-runs is rate limiting the tenant, or every reader of stored results is "
        "busy: try again after Retry-After seconds",
        400: "a value the stored result's reader cannot take (a cursor, an offset or limit)",
        503: "the reader could not read the stored result (its engine's error, named)",
    }
    problem = {PROBLEM_MEDIA_TYPE: {"schema": Problem.model_json_schema()}}
    validation = {
        "application/json": {"schema": {"$ref": "#/components/schemas/HTTPValidationError"}}
    }
    return {
        status: {
            "description": why[status],
            "content": problem | (validation if status == 422 else {}),
        }
        for status in statuses
    }


def mount(app: FastAPI, agent: Agent, *, path: str, identity: Identity | None) -> None:
    app.include_router(_router(_Surface(agent, identity, path), path))
    _describe(app, agent)


def _describe(app: FastAPI, agent: Agent) -> None:
    """The surface in the app's OpenAPI document: the ``agui`` tag, and a title and
    description for an app that has not named itself."""
    tags = app.openapi_tags or []
    if not any(t.get("name") == TAG["name"] for t in tags):
        app.openapi_tags = [*tags, TAG]
    if app.title == "FastAPI":  # FastAPI's default: nobody named this app
        app.title = f"{agent.id} agent"
        app.description = app.description or (
            f"The {agent.id} agent, served by trellis-harness: AG-UI chat (tag `agui`)."
        )
        if app.version == "0.1.0":  # FastAPI's default too
            app.version = _version()
    app.openapi_schema = None  # built again, with the routes just added


class _Surface:
    def __init__(self, agent: Agent, identity: Identity | None, path: str) -> None:
        self.agent = agent
        self.identity = identity
        #: where the surface is mounted: a ``file`` event's ``url`` is below it
        self.path = path
        self.hub = Hub()
        self.threads = Threads(agent, files=path)
        self._tasks: set[asyncio.Task[None]] = set()
        #: the client run ids being started now: taken before the first await, so a client's
        #: retry racing its first try is refused rather than started a second time
        self._starting: set[str] = set()
        #: the calls route's latest click of each (run, call, tool, arguments) sent with no
        #: ``runId``: the run it started, once it has one (:meth:`_double_click`)
        self._clicks: LRU[tuple[str, ...], asyncio.Future[str]] = LRU()

    async def user(self, request: Request) -> str:
        """The caller: ``identity(request)``, else the trusted header (``401`` without one)."""
        if self.identity is None:
            try:
                raw = request.headers.get(IDENTITY_HEADER)
                return trusted_user(raw, await self.agent.harness._tenant())
            except IdentityRefused as exc:
                raise HTTPException(401, str(exc)) from exc
        found = self.identity(request)
        user = await found if inspect.isawaitable(found) else found
        if not user:
            raise HTTPException(401, "no user")
        return user

    async def run(self, body: RunAgentInput, user: str) -> tuple[RunBuffer, int]:
        """Start the run (or its resume) in the background; its buffer, and the number of
        the last event the caller already has."""
        agent = self.agent
        tenant = await agent.harness._tenant()
        if body.resume:
            return await self._resume(body, body.resume[-1], user, tenant)
        if (result := body.tool_result()) is not None:
            answer = await self._tool_answer(body, result, user, tenant)
            return await self._resume(body, answer, user, tenant)
        stale = HTTPException(422, "runId must be a new identifier (letters, digits, -_.:)")
        if body.run_id and self._taken(body.run_id):
            raise stale
        try:
            mode = Mode(body.forwarded.mode)
        except ValueError as exc:
            raise HTTPException(422, f"forwardedProps.mode: {exc}") from exc
        payload = body.latest_user_text() or from_client(body.state)
        if payload is None or payload in ("", {}):  # an empty message and no state
            raise HTTPException(422, "a blank message opens no run: say something")
        claimed = body.run_id
        if claimed:  # claimed before the first await: the same runId sent twice at once is one run
            self._starting.add(claimed)
        try:
            # one the run store has (another replica's, one the hub forgot): never attempted
            # again under this caller's name
            if claimed and await agent.harness.runs.get(claimed, tenant=tenant) is not None:
                raise stale
            attached = await self._attached(body, user, tenant)
            try:
                record = await agent._opened(
                    payload,
                    user=user,
                    thread=body.thread_id,
                    tenant=tenant,
                    run_id=body.run_id,
                    document_ids=attached or None,
                    mode=mode,
                    app=_frontend(body),
                )
            except ConfigurationError as exc:  # a blank message: no run
                raise HTTPException(422, str(exc)) from exc
            buffer = self.hub.open(record.run_id, user)
        finally:
            if claimed:
                self._starting.discard(claimed)
        self._launch(
            buffer,
            body.thread_id,
            record.run_id,
            lambda listen: pipeline.attempt(agent, record, payload, listener=listen, mode=mode),
        )
        return buffer, -1

    async def _tool_answer(
        self, body: RunAgentInput, result: InputMessage, user: str, tenant: str
    ) -> Resume:
        """The resume a front end's tool result is: the answer to the interrupt of the
        thread's paused run that waits on that call (``409`` when none does: the call was
        answered already, or is not a front-end tool's)."""
        agent = self.agent
        async for summary in agent.harness.runs.iterate(
            status=RunStatus.PAUSED,
            agent_id=agent.id,
            thread_id=body.thread_id,
            tenant=tenant,
            max_pages=1,
        ):
            awaiting = summary.awaiting
            call = awaiting.tool_call if awaiting is not None else None
            if (
                awaiting is not None
                and call is not None
                and call.idempotency_key == result.tool_call_id
                and FRONTEND_TOOL in (awaiting.payload or {})
            ):
                text = result.text()
                answer = text if text is not None or result.error is None else result.error
                return Resume(interrupt_id=awaiting.interrupt_id, payload=answer)
        raise HTTPException(
            409,
            f"{BAD_RESUME}: no paused run of this thread waits on tool call {result.tool_call_id}",
        )

    async def _attached(self, body: RunAgentInput, user: str, tenant: str) -> list[str]:
        """The documents the latest user message attaches (``run(document_ids=)``), each one the
        memory service lets the caller read — it decides, as for any read of a document: one
        it refuses or does not know is ``404``."""
        latest = body.latest_user()
        try:
            ids = latest.attached() if latest is not None else []
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not ids:
            return []
        memory = self.agent.harness.memory
        if memory is None:
            raise HTTPException(
                422, "attachments are documents of the memory service: set MEMORY_URL"
            )
        scope = memory.for_user(tenant, user, body.thread_id)
        for document_id in dict.fromkeys(ids):
            try:
                await scope.document(document_id)
            except (NotFoundError, AuthorizationError) as exc:
                raise HTTPException(404, f"no document {document_id} for this caller") from exc
        return ids

    async def _resume(
        self, body: RunAgentInput, answer: Resume, user: str, tenant: str
    ) -> tuple[RunBuffer, int]:
        agent = self.agent
        record = await agent.harness.runs.get(run_of(answer.interrupt_id), tenant=tenant)
        if (
            record is None
            or record.thread_id != body.thread_id
            or run_user(record) != user  # a thread id is its user's own name for the chat
            or record.awaiting is None
        ):
            raise HTTPException(404, "no such interrupt for this thread")
        assignee = record.awaiting.assignee
        if not answers(assignee, user):
            raise HTTPException(409, f"{BAD_RESUME}: it is {assignee}'s to answer, not yours")
        try:
            decision = _decision(answer, record.awaiting)
            record, resolution = await agent._resolution(
                answer.interrupt_id,
                decision,
                answer.payload,
                user,
                tenant=tenant,
                comment=answer.comment,
                remember=answer.remember,
            )
        except (ConfigurationError, ValueError) as exc:
            raise HTTPException(409, f"{BAD_RESUME}: {exc}") from exc
        buffer = self.hub.open(record.run_id, user)
        after = buffer.last
        app = _frontend_now(record.metadata, body)
        self._launch(
            buffer,
            body.thread_id,
            record.run_id,
            lambda listen: agent._continue(record, resolution, listen, app=app),
            answered=record,
        )
        return buffer, after

    async def cancel(self, request: Request, run_id: str) -> RunStatus:
        """Cancel the user's own run of this agent — one it acts for (``identity.run_user``: a
        scheduled run's is its ``on_behalf_of``): 404 for anyone else's, 409 once it ended."""
        tenant = (await self._own_run(request, run_id)).tenant_id
        try:
            record = await self.agent.cancel(run_id, reason=CANCELLED_BY_USER, tenant=tenant)
        except ConflictError as exc:
            raise HTTPException(409, f"run {run_id} already ended") from exc
        return record.status

    async def artifact(self, request: Request, run_id: str, artifact_id: str) -> Response:
        """The data the interrupt the user's own run waits on carries by reference — a run it
        acts for (``identity.run_user``) —: 404 for anyone else's run."""
        user = await self.user(request)
        agent = self.agent
        tenant = await agent.harness._tenant()
        record = await agent.harness.runs.get(run_id, tenant=tenant)
        awaiting = record.awaiting if record is not None else None
        ref = awaiting.payload_ref if awaiting is not None else None
        if (
            record is None
            or record.agent_id != agent.id
            or run_user(record) != user
            or ref is None
            or ref.artifact_id != artifact_id
        ):
            raise HTTPException(404, f"no artifact {artifact_id}")
        data = await agent.harness.runs.artifacts.download(artifact_id, tenant=tenant)
        if data is None:
            raise HTTPException(404, f"no artifact {artifact_id}")
        return Response(data, media_type=ref.mime_type or "application/octet-stream")

    async def file(self, request: Request, run_id: str, name: str) -> Response:
        """A file the run kept (``Runtime.save_file``), for the run's own user only — whom it
        acts for (``identity.run_user``: a scheduled run's is its ``on_behalf_of``), the user
        it kept the file for: its path is rebuilt from the run's record (``files.scope``), so
        no other user's is reachable."""
        who = RunIdentity.of(await self._own_run(request, run_id))
        folder = scope(who.tenant, who.user, who.conversation, run_id)
        store = self.agent.harness.files
        try:
            size = await store.size(folder, name)
        except ToolError:  # not a file name
            size = None
        if size is None:
            raise HTTPException(404, f"no file {name}")
        link = await store.link(folder, name)
        if link is not None:
            return RedirectResponse(link, status_code=307)
        kind = StoredFile.kind_of(name)
        # an image the page shows where it is (``<img src=url>``); any other file is saved,
        # never opened as a page of this origin (an svg or html file runs scripts)
        shown = "inline" if kind in SHOWN else "attachment"
        headers = {
            "Content-Length": str(size),
            "Content-Disposition": f'{shown}; filename="{name}"',
            "X-Content-Type-Options": "nosniff",
        }
        return StreamingResponse(store.chunks(folder, name), media_type=kind, headers=headers)

    async def _own_run(self, request: Request, run_id: str) -> RunRecord:
        """The caller's own run ``run_id`` (one it acts for): 404 for anyone else's — the one
        check every read of what a run showed (a table, a page) and every action makes."""
        user, agent = await self.user(request), self.agent
        tenant = await agent.harness._tenant()
        record = await agent.harness.runs.get(run_id, tenant=tenant)
        if record is None or record.agent_id != agent.id or run_user(record) != user:
            raise HTTPException(404, f"no run {run_id}")
        return record

    async def stored(self, request: Request, run_id: str, ref: str) -> Source:
        """The result the user's own run kept under ``ref``, a stored ref or the call its cut
        event names (``shown.kept``): 404 for anyone else's run, or one it kept nothing of —
        one the model read whole said to have no tables, the whole-result route serving it."""
        record = await self._own_run(request, run_id)
        text = await shown.kept(self.agent.harness, record, ref)
        if text is None:
            if await shown.whole(self.agent.harness, record, ref) is not None:
                raise HTTPException(404, NO_TABLES.format(ref=ref, run=run_id))
            raise HTTPException(404, f"no result {ref} of run {run_id}")
        return text

    async def outline(self, request: Request, run_id: str, ref: str) -> Outline:
        """The tables of the stored result (:meth:`stored`), read off the event loop."""
        text = await self.stored(request, run_id, ref)
        record = await self._own_run(request, run_id)
        base = await shown.told_base(self.agent.harness, record, ref)
        return await _read(shown.off_loop(lambda: shown.outline(ref, text, base)))

    async def page(self, request: Request, run_id: str, ref: str, table: str) -> TablePage:
        """A page of ``table`` of the stored result, as the query string asks it, read off the
        event loop: 404 for a table it has not, 422 naming what else is wrong (:class:`~
        trellis.harness.views.BadPage`), 400 for a value the reader cannot take."""
        text = await self.stored(request, run_id, ref)
        record = await self._own_run(request, run_id)
        base = await shown.told_base(self.agent.harness, record, ref)
        asked = request.query_params
        return await _read(shown.off_loop(lambda: _paged(ref, text, table, asked, base)))

    async def whole(self, request: Request, run_id: str, ident: str) -> dict[str, Any]:
        """A part of the whole result the user's own run has under ``ident`` (``shown.whole``):
        ``offset`` and ``limit`` in characters (at most :data:`WHOLE_CHARS` at once); 404 for
        anyone else's run, or a result it does not keep."""
        asked = request.query_params
        offset = _count("offset", asked.get("offset"), 0)
        limit = min(_count("limit", asked.get("limit"), WHOLE_CHARS), WHOLE_CHARS)
        record = await self._own_run(request, run_id)
        text = await _read(shown.whole(self.agent.harness, record, ident))
        if text is None:
            raise HTTPException(404, f"no result {ident} of run {run_id}")
        part = text[offset : offset + limit]
        end = offset + len(part)
        ahead = end if end < len(text) else None
        return {"id": ident, "offset": offset, "total": len(text), "text": part, "next": ahead}

    async def call_action(
        self, request: Request, run_id: str, call_id: str, tool: str, body: CallInput
    ) -> tuple[RunBuffer, int]:
        """An event on what call ``call_id`` of the user's own run put on the screen (its
        arguments, stored rows in them by data reference: ``tools.actions.keep_call``): a call
        of the agent's ``tool`` with the arguments the front end gives, asked of a turn of the
        run's conversation — decided there, at the one decision point, as any call. 404 for
        anyone else's run, or a call that put no stored rows on its screen."""
        record = await self._own_run(request, run_id)
        found = await actions.kept_call(self.agent.harness, RunIdentity.of(record), call_id)
        if found is None:
            raise HTTPException(404, f"no call {call_id} of run {run_id} put rows on the screen")
        if actions.unmade(self.agent, tool):  # its framework runs it in its graph, never here
            raise HTTPException(422, actions.UNMADE.format(tool=tool))
        asked = {"name": tool, "tool": tool, "args": body.args}
        payload = actions.said(tool, call_id, tool, body.args)
        if body.run_id:  # the click's own id, as ``/run`` takes one
            return await self._clicked(record, asked, payload, body.run_id)
        key = (record.tenant_id, run_id, call_id, tool, json.dumps(body.args, sort_keys=True))
        earlier, mine = self._clicks.get(key), asyncio.get_running_loop().create_future()
        self._clicks[key] = mine  # before the first await: a click racing it finds this one
        try:
            if earlier is not None and (held := await self._double_click(earlier)):
                raise HTTPException(409, f"{tool}: the same call is under way in run {held}")
            buffer, turn = await self._acted(record, asked, payload)
        except BaseException:
            if self._clicks.get(key) is mine:  # none of it ran: the earlier click stays latest
                self._clicks.discard(key)
                if earlier is not None:
                    self._clicks[key] = earlier
            mine.set_result("")  # no run: a click waiting on this one runs
            raise
        mine.set_result(turn)
        return buffer, -1

    def _taken(self, run_id: str) -> bool:
        """Whether a client's ``runId`` names no new run: not an identifier, or one this
        surface serves or is starting."""
        return (
            safe_id(run_id) != run_id
            or self.hub.get(run_id) is not None
            or run_id in self._starting
        )

    async def _clicked(
        self, record: RunRecord, asked: dict[str, Any], payload: str, run_id: str
    ) -> tuple[RunBuffer, int]:
        """A click sent with its own ``runId``: started once — ``422``, as ``/run``'s, for one
        that names a run already (sent again, or twice at once)."""
        stale = HTTPException(422, "runId must be a new identifier (letters, digits, -_.:)")
        if self._taken(run_id):
            raise stale
        self._starting.add(run_id)
        try:
            if await self.agent.harness.runs.get(run_id, tenant=record.tenant_id) is not None:
                raise stale
            buffer, _ = await self._acted(record, asked, payload, run_id=run_id)
        finally:
            self._starting.discard(run_id)
        return buffer, -1

    async def _double_click(self, earlier: asyncio.Future[str]) -> str | None:
        """The run of the same click sent before with no ``runId`` (``earlier``), when it is a
        call that is no read — decided so at the one decision point (its ``decision`` or
        ``tool_notice`` event's risk, or its pause for an approval) — still running or waiting
        for its approval; ``None`` when it is a read, ended, or never started."""
        run_id = await asyncio.shield(earlier)  # a caller that goes leaves it to the others
        buffer = self.hub.get(run_id)
        if buffer is None:  # it started no run (``""``), or this surface no longer holds it
            return None
        risk = None
        async for _, event in buffer.read(-1):
            if event.name in (DECISION, NOTICE):
                risk = event.value.get("side_effects", risk)
            if risk == "read":
                return None
            if risk and not buffer.finished:  # decided no read, running
                return run_id
        ended = buffer.events[-1][1].outcome  # its last attempt's end: a pause, or its end
        return run_id if getattr(ended, "type", None) is OutcomeType.INTERRUPT else None

    async def _acted(
        self, record: RunRecord, asked: dict[str, Any], payload: str, run_id: str | None = None
    ) -> tuple[RunBuffer, str]:
        """The action ``asked`` made by a turn of ``record``'s conversation (``tools.actions.
        turn``), its input ``payload``: the turn's events, and its run."""
        agent, who = self.agent, RunIdentity.of(record)
        app = dataclasses.replace(Frontend.of(record.metadata) or Frontend(), action=asked)
        turn = await agent._opened(
            payload,
            user=who.user,
            thread=record.thread_id,
            tenant=record.tenant_id,
            run_id=run_id,
            app=app,
        )
        buffer = self.hub.open(turn.run_id, who.user)
        assert record.thread_id is not None  # a run this surface started has its thread
        self._launch(
            buffer,
            record.thread_id,
            turn.run_id,
            lambda listen: pipeline.attempt(agent, turn, payload, listener=listen),
        )
        return buffer, turn.run_id

    async def logged(self, run_id: str, user: str, after: int) -> AsyncIterator[str]:
        """A run this process did not serve, from agent-runs' event log: its events numbered
        past ``after`` as AG-UI events (``hub.number_of``), live until it ends. Only the
        run's own user (whom it acts for: ``identity.run_user``); 404 without agent-runs, or
        for anyone else's run."""
        agent = self.agent
        store = event_log(agent.harness.runs)
        if store is None:
            raise HTTPException(404, f"no run {run_id} here")
        tenant = await agent.harness._tenant()
        record = await agent.harness.runs.get(run_id, tenant=tenant)
        if record is None or record.agent_id != agent.id or run_user(record) != user:
            raise HTTPException(404, f"no run {run_id}")
        # from the start: the activity lines count the calls before ``after`` too
        entries = store.stream_events(run_id, after=0, tenant=tenant)
        activity = Activity()

        async def read() -> AsyncIterator[str]:
            async for entry in entries:
                translated = translate(entry.event, files=self.path)
                grouped = activity.seen(entry.event)
                number = number_of(entry.event)  # as the replica that served it numbered it
                if number <= after:
                    continue
                if translated is not None:
                    yield encode(translated, number)
                if grouped is not None:
                    yield encode(grouped, number)

        return read()

    def _launch(
        self,
        buffer: RunBuffer,
        thread_id: str,
        run_id: str,
        execute: Callable[[Callable[[RunEvent], None]], Awaitable[Result]],
        *,
        answered: RunRecord | None = None,
    ) -> None:
        stream = _Stream(self, buffer, thread_id, run_id, answered)
        task = asyncio.create_task(stream.guarded(execute), name=f"agui:{run_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


class _Stream:
    """A run's stream that ``_Surface._launch`` starts. ``answered``: the paused run a resume
    answers. One that came from the queue (a schedule's) goes back to it: its stream follows
    the next attempt, which a worker runs here or on another replica (:meth:`followed`), until
    that one ends or asks again. Otherwise this attempt's own end. Its stream ends when the
    attempt returns, not at the event that announces the end: the attempt still writes its turn
    to memory (the next turn's window reads it) and runs its end hooks after it — a client that
    sends the next message, or a resume, once the stream closed finds them done."""

    def __init__(
        self,
        surface: _Surface,
        buffer: RunBuffer,
        thread_id: str,
        run_id: str,
        answered: RunRecord | None,
    ) -> None:
        self.surface = surface
        self.buffer = buffer
        self.thread_id = thread_id
        self.run_id = run_id
        self.answered = answered
        #: the run's end is on the stream: nothing after it is
        self.ended = False
        self.activity = buffer.activity  # the run's calls, its earlier attempts' here included

    def listen(self, event: RunEvent) -> None:
        self.heard(event, self.surface.agent.hooks.event(event))

    def heard(self, event: RunEvent, shown: RunEvent) -> None:
        if self.ended:
            # the protocol has no event of a run after its end: one it emits later (its
            # end hooks', a write that failed after the answer) is not on its stream
            return
        translated = translate(shown, files=self.surface.path)
        number = number_of(event)  # the same on every replica (``hub.number_of``)
        if translated is not None:
            self.ended = self.ended or event.type is RunEventType.RUN_FINISHED
            self.buffer.publish(translated, number)
        grouped = self.activity.seen(shown)
        if grouped is not None:
            self.buffer.publish(grouped, number)

    async def followed(self, paused: RunRecord) -> bool:
        """The attempts after the one that paused, as the run's events carry them (with the
        agent's ``on_output`` hooks applied); whether its end is on the stream after them."""
        agent, run_id, buffer = self.surface.agent, self.run_id, self.buffer
        heard_any = False
        live = cast("AsyncGenerator[RunEvent]", agent.events(run_id, tenant=paused.tenant_id))
        async with contextlib.aclosing(live) as events:
            async for shown in events:
                if shown.attempt > paused.attempt:
                    heard_any = True
                    self.heard(shown, shown)
                if self.ended:
                    await _settled(agent.harness.runs, run_id, paused.tenant_id, shown.attempt)
                    return False
        # an end not heard (cancelled while it waited, or over before this process followed
        # it): said from its record, its reply's text unless some of the attempt was heard
        record = await agent.harness.runs.get(run_id, tenant=paused.tenant_id)
        replied = _reply(record, None) if record is not None and record.final else []
        for said in replied[-1:] if heard_any else replied:
            buffer.publish(said, buffer.last + 1, final=said is replied[-1])
        return bool(replied)

    async def guarded(
        self, execute: Callable[[Callable[[RunEvent], None]], Awaitable[Result]]
    ) -> None:
        code = RUN_ABORTED
        try:
            result = await execute(self.listen)
            if (
                self.answered is not None
                and result.status is RunStatus.QUEUED
                and not self.ended
                and await self.followed(self.answered)
            ):
                return
        except EngineChanged as exc:  # its answer was not taken: the run waits still
            result, message, code = None, str(exc), exc.code
        except Exception as exc:
            log.exception("chat run %s failed", self.run_id)
            result = None
            message = str(exc)
        else:
            message = "the run ended without a result"
        if self.ended:
            self.buffer.finish()
        else:
            ending = _ending(result, self.thread_id, self.run_id, message, code)
            self.buffer.publish(ending, self.buffer.last + 1, final=True)


async def _settled(runs: RunStore, run_id: str, tenant: str, attempt: int) -> None:
    """Until the run store has the end of the run's ``attempt`` its event log told (at most
    :data:`SETTLE_SECONDS`): a client that answers or reads the run as its stream closes finds
    it paused or ended, not still at work."""

    async def working() -> bool:
        record = await runs.get(run_id, tenant=tenant)
        return (
            record is not None and record.status is RunStatus.RUNNING and record.attempt == attempt
        )

    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(SETTLE_SECONDS):
            while await working():  # noqa: ASYNC110 - the run store's state: it sends no event
                await asyncio.sleep(SETTLE_PAUSE)


def _version() -> str:
    try:
        return metadata.version("trellis-harness")
    except metadata.PackageNotFoundError:  # a source tree never installed
        return "0"


def _paged(
    ref: str, text: Source, table: str, asked: QueryParams, base: str | None = None
) -> TablePage:
    """A page of ``table`` — by its outline's name or the SQL name the model was told (``base``:
    ``shown.named_table``, as a binding reads it) — as the query string ``asked`` says
    (:meth:`_Surface.page`); 404 naming every table the other way."""
    named = shown.named_table(text, table, base)  # every table, not the outline's budget
    if named is None:
        told = ", ".join(shown.told_names_of(text, base))
        raise HTTPException(404, f"no table {table} in {ref}: its tables are {told}")
    return shown.page(
        text,
        named,
        columns=_listed(asked.get("columns")) or None,
        where=[_condition(w) for w in asked.getlist("where")],
        search=asked.get("search"),
        sort=[(c.removeprefix("-"), c.startswith("-")) for c in _listed(asked.get("sort"))],
        group=_listed(asked.get("group")),
        sums=_listed(asked.get("sum")),
        limit=_limit(asked.get("limit")),
        cursor=asked.get("cursor"),
        rows=asked.get("rows", "arrays"),
        ref=ref,
    )


async def _read[T](reading: Awaitable[T]) -> T:
    """A read of a stored result as the routes answer it: 422 naming what the asker got wrong
    (``BadPage``), 400 for a value the reader cannot take, 429 when every reader is busy
    (``Retry-After``: ``shown.Busy``), 503 when the reader failed (``shown.Unreadable``)."""
    try:
        return await reading
    except BadPage as exc:
        raise HTTPException(422, str(exc)) from exc
    except (ValueError, OverflowError) as exc:
        raise HTTPException(400, f"the request cannot be read: {exc}") from exc
    except shown.Busy as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After": "1"}) from exc
    except shown.Unreadable as exc:
        raise HTTPException(503, str(exc)) from exc


def _count(name: str, value: str | None, default: int) -> int:
    """A query parameter that is a count of characters, 0 or more (``default`` when not given)."""
    if value is None:
        return default
    if not value.isdigit():
        raise HTTPException(400, f"{name}={value}: say a number of characters, 0 or more")
    return int(value)


def _listed(value: str | None) -> list[str]:
    """A comma-separated query parameter's entries."""
    return [v for v in (value or "").split(",") if v]


def _condition(value: str) -> tuple[str, str, str]:
    """A ``where`` parameter, ``column:op:value``."""
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise BadPage(f"where={value}: say column:op:value")
    return parts[0], parts[1], parts[2]


def _limit(value: str | None) -> int:
    """The ``limit`` parameter: a positive number of rows (50 when not given)."""
    if value is None:
        return shown.PAGE_ROWS
    if not value.isdigit() or int(value) < 1:
        raise BadPage(f"limit={value}: say a number of rows, 1 or more")
    return int(value)


def _router(surface: _Surface, path: str) -> APIRouter:
    router = APIRouter(prefix=path, tags=["agui"])

    @router.post(
        "/run",
        summary="Run the agent for a thread and stream AG-UI events",
        response_class=EventStream,
        responses={200: _SSE_DOC, **_refusals(401, 404, 409, 422, 429)},
    )
    async def run(request: Request, body: RunAgentInput) -> Response:
        """A new run (the client's `runId`, or one the harness names) executes in the
        background and its events stream back; a `resume` entry answers the interrupt a paused
        run of the thread waits on instead."""

        async def started() -> tuple[RunBuffer, int]:
            return await surface.run(body, await surface.user(request))

        return await _streamed(request, started)

    @router.get(
        "/runs/{run_id}/events",
        summary="Reconnect to a run's events",
        response_class=EventStream,
        responses={200: _SSE_DOC, **_refusals(401, 404)},
    )
    async def events(
        request: Request,
        run_id: str,
        after: int = -1,
        last_event_id: int | None = Header(default=None),
    ) -> Response:
        """The run's events after `Last-Event-ID` (or `?after=`), then live until it
        finishes. Only the run's own user, on the replica that served it."""
        start = last_event_id if last_event_id is not None else after
        try:
            user = await surface.user(request)
            buffer = surface.hub.get(run_id)
            if buffer is None:
                return EventStream(await surface.logged(run_id, user, start))
            if buffer.user != user:
                raise HTTPException(404, f"no run {run_id} here")
        except HTTPException as exc:
            return _problem(exc, request)
        return EventStream(_sse(buffer, start))

    @router.get(
        "/threads/{thread_id}/events",
        summary="Every run of a chat thread, scheduled ones included",
        response_class=EventStream,
        responses={200: _SSE_DOC, **_refusals(401)},
    )
    async def thread_events(
        request: Request,
        thread_id: str,
        after: str | None = None,
        last_event_id: str | None = Header(default=None),
    ) -> Response:
        """The caller's thread: its latest runs after `Last-Event-ID` (or `?after=`; ids are
        `<runId>:<number>`), then each run that starts in it, the runs its schedules fire
        included (a scheduled run with nothing to report is left out), until the client
        goes."""
        try:
            user = await surface.user(request)
        except HTTPException as exc:
            return _problem(exc, request)
        tenant = await surface.agent.harness._tenant()
        return EventStream(surface.threads.stream(tenant, user, thread_id, last_event_id or after))

    @router.post(
        "/runs/{run_id}/cancel",
        summary="Cancel a run",
        responses={
            200: {
                "description": 'the run stopped: `{"runId", "status"}`',
                "content": {"application/json": {}},
            },
            **_refusals(401, 404, 409),
        },
    )
    async def cancel(request: Request, run_id: str) -> Response:
        """Stop the run, whatever it is doing: it ends `CANCELLED` and its event stream with
        `RUN_FINISHED`. Only the run's own user; `409` once the run ended."""
        try:
            status = await surface.cancel(request, run_id)
        except HTTPException as exc:
            return _problem(exc, request)
        return JSONResponse({"runId": run_id, "status": status.value})

    @router.get(
        "/runs/{run_id}/artifacts/{artifact_id}",
        summary="Data the interrupt a paused run waits on carries by reference",
        response_class=Response,
        responses={
            200: {
                "description": "the artifact's bytes, as the media type it was stored with",
                "content": {"application/json": {}, "application/octet-stream": {}},
            },
            **_refusals(401, 404),
        },
    )
    async def artifact(request: Request, run_id: str, artifact_id: str) -> Response:
        """The bytes of the `payload_ref` of the interrupt the run waits on (an `ask`
        table or diff), from agent-runs — so any replica serves them. Only the run's own
        user."""
        try:
            return await surface.artifact(request, run_id, artifact_id)
        except HTTPException as exc:
            return _problem(exc, request)

    @router.get(
        "/runs/{run_id}/files/{name}",
        summary="A file the run kept for its user",
        response_class=Response,
        responses={
            200: {
                "description": "the file's bytes (a store that signs no links)",
                "content": {"application/octet-stream": {}},
            },
            307: {"description": "a link the store signed, valid five minutes"},
            **_refusals(401, 404),
        },
    )
    async def file(request: Request, run_id: str, name: str) -> Response:
        """A file the run kept for its user, at the `url` its `file` event gives: a redirect
        to a short-lived signed link (GCS, S3, Azure), else its bytes (a PNG, JPEG, GIF or WebP
        picture shown inline, any other file a download). Only the run's own user."""
        try:
            return await surface.file(request, run_id, name)
        except HTTPException as exc:
            return _problem(exc, request)

    _action_route(router, surface)

    @router.get(
        "/runs/{run_id}/results/{ref}/tables",
        summary="The tables of a result the run stored by reference",
        responses=_refusals(401, 404, 429, 503),
    )
    async def tables(request: Request, run_id: str, ref: str) -> Response:
        """The tables of the result the run stored as `ref` (a `TOOL_CALL_RESULT`'s
        `artifacts`, a data reference's): each its name, path, rows, columns and a sample. Only
        the run's own user."""
        try:
            return JSONResponse({"tables": (await surface.outline(request, run_id, ref))["tables"]})
        except HTTPException as exc:
            return _problem(exc, request)

    _whole_route(router, surface)

    @router.get(
        "/runs/{run_id}/results/{ref}/tables/{table}",
        summary="A page of a table of a result the run stored by reference",
        responses=_refusals(400, 401, 404, 422, 429, 503),
    )
    async def table(request: Request, run_id: str, ref: str, table: str) -> Response:
        """A page of `table`: `columns=a,b`, `where=col:op:value` (repeated; op one of eq ne gt
        ge lt le contains), `search`, `sort=col,-col2`, `group` and `sum`, `limit` (at most
        200), `cursor` (the page before's `next`). `{columns, rows, total, next}`. Only the
        run's own user."""
        try:
            return JSONResponse(await surface.page(request, run_id, ref, table))
        except HTTPException as exc:
            return _problem(exc, request)

    return router


def _whole_route(router: APIRouter, surface: _Surface) -> None:
    """``GET {path}/runs/{run_id}/results/{ident}``: the whole of a result (``_Surface.whole``)."""

    @router.get(
        "/runs/{run_id}/results/{ident}",
        summary="The whole of a tool call's result whose event carried a cut preview",
        responses=_refusals(400, 401, 404, 429, 503),
    )
    async def result(request: Request, run_id: str, ident: str) -> Response:
        """The whole result a `TOOL_CALL_RESULT` stands for, by the call its cut preview names
        (`result`) or the `ref` the run stored it under, a part at a time: `offset` and
        `limit` in characters (at most 1,000,000). `{id, offset, total, text, next}`: `text`
        the result's text (JSON for a structured one), `next` the offset of the part after.
        Only the run's own user."""
        try:
            return JSONResponse(await surface.whole(request, run_id, ident))
        except HTTPException as exc:
            return _problem(exc, request)


def _action_route(router: APIRouter, surface: _Surface) -> None:
    """``POST {path}/runs/{run_id}/calls/{call_id}/actions/{tool}`` (``tools.actions``)."""

    @router.post(
        "/runs/{run_id}/calls/{call_id}/actions/{tool}",
        summary="Make a call of an event on what a tool call of the run put on the screen",
        response_class=EventStream,
        responses={200: _SSE_DOC, **_refusals(401, 404, 429)},
    )
    async def call_action(
        request: Request, run_id: str, call_id: str, tool: str, body: CallInput
    ) -> Response:
        """An event on the payload call `call_id` put on the screen with stored rows in it
        (a UI tool's own arguments, data references in them): one governed call of the
        agent's `tool` with `args`, made by a turn of the run's conversation whose AG-UI
        events stream back. Only the run's own user, and only a call that put stored rows on
        its screen."""
        return await _streamed(
            request, lambda: surface.call_action(request, run_id, call_id, tool, body)
        )


async def _streamed(
    request: Request, started: Callable[[], Awaitable[tuple[RunBuffer, int]]]
) -> Response:
    """The events of the run ``started`` opens, as SSE; a refusal as a problem document (a
    start agent-runs throttles: ``429`` with ``Retry-After``)."""
    try:
        buffer, after = await started()
    except HTTPException as exc:
        return _problem(exc, request)
    except Throttled as exc:
        wait = {"Retry-After": f"{math.ceil(exc.retry_after or 1)}"}
        return _problem(HTTPException(429, str(exc), headers=wait), request)
    return EventStream(_sse(buffer, after))


def _problem(exc: HTTPException, request: Request) -> JSONResponse:
    code = PROBLEM_CODES.get(exc.status_code, "INTERNAL")
    body = Problem(
        type=f"urn:trellis:problem:{code.lower()}",
        title=code.capitalize(),
        status=exc.status_code,
        detail=str(exc.detail),
        instance=request.url.path,
        code=code,
        retryable=exc.status_code == 429,
    )
    return JSONResponse(
        body.model_dump(),
        status_code=exc.status_code,
        media_type=PROBLEM_MEDIA_TYPE,
        headers=exc.headers,
    )


async def _sse(buffer: RunBuffer, after: int) -> AsyncIterator[str]:
    async for number, event in buffer.read(after):
        yield encode(event, number)


def _frontend(body: RunAgentInput) -> Frontend:
    """What the request's front end gives the run: its tools, context, state and the person's
    zone (one that is not an IANA zone is left out) — nothing of them, and the run still has
    a front end, whose person reads it (``Runtime.attended``)."""
    stated = "state" in body.model_fields_set and body.state is not None
    return Frontend(
        tools=tuple(t.model_dump(exclude_none=True) for t in body.tools),
        context=tuple(c.model_dump() for c in body.context),
        state=body.state,
        stated=stated,
        timezone=zone_of(body.forwarded.timezone),
    )


def _frontend_now(metadata: Mapping[str, Any], body: RunAgentInput) -> Frontend | None:
    """What the run's front end gives a resume: what the run kept, its state the one the
    request sends (the front end holds it: the changes the run streamed are in it); ``None``
    to keep it all."""
    if "state" not in body.model_fields_set or body.state is None:
        return None
    kept = Frontend.of(metadata) or Frontend()
    return Frontend(
        tools=kept.tools, context=kept.context, state=body.state, stated=True, action=kept.action
    )


def _decision(answer: Resume, awaiting: Interrupt) -> InterruptDecision:
    """The contracts decision a protocol resume entry means: ``cancelled`` abandons the run;
    an approval is answered ``true`` (approve), ``false`` (reject) or with the edited
    arguments, or with the value of one of its options (allow once, for this conversation,
    always, deny: ``governance.decision.choices``); anything else answers a question. The
    ``decision`` extension names it."""
    if answer.decision is not None:
        return answer.decision
    if answer.status is ResumeStatus.CANCELLED:
        return InterruptDecision.CANCEL
    if awaiting.reason is not InterruptReason.APPROVAL or answer.payload in awaiting.option_values:
        return InterruptDecision.ANSWER
    if answer.payload is True:
        return InterruptDecision.APPROVE
    if answer.payload is False:
        return InterruptDecision.REJECT
    if isinstance(answer.payload, dict):
        return InterruptDecision.EDIT
    raise ValueError(
        "an approval is answered with true, false, the edited arguments or one of its options"
    )


def _ending(result: Any, thread_id: str, run_id: str, message: str, code: str) -> AGUIEvent:
    """What a run that ended without announcing it (cancelled while paused, an error before
    its first event) tells its client."""
    if isinstance(result, Result) and result.status is RunStatus.CANCELLED:
        return AGUIEvent(
            type=AGUIEventType.RUN_FINISHED,
            thread_id=thread_id,
            run_id=run_id,
            outcome=Outcome(type=OutcomeType.CANCELLED),
        )
    return AGUIEvent(
        type=AGUIEventType.RUN_ERROR,
        thread_id=thread_id,
        run_id=run_id,
        message=message,
        code=code,
    )
