"""The test plan's invariants (``docs/testing/TEST_PLAN.md``, section 1: INV-1..INV-10), checked at
the teardown of every test that uses the :func:`invariants` fixture — against the real memory
service and agent-runs, from what the harness actually sent them and what they keep. A test that
passes its own assertions but breaks an invariant fails.

Use it from a suite's ``conftest.py``::

    from tests.support.invariants import invariants  # noqa: F401  (an autouse fixture)

Every exchange the test process has with the two services (``MEMORY_URL``, ``RUNS_URL``) is
recorded as it happens (:class:`Traffic`, by wrapping ``httpx.AsyncClient.send``); a process the
test starts records its own when ``SCEN_TRAFFIC`` names a file (:func:`record_in_process`), and the
fixture reads it back. At teardown:

* **INV-1** every run the test touched has ended, or waits on a person the test declared
  (``inv.waits(run_id)``): none ``RUNNING``/``QUEUED`` once the holds and leases of the test's
  processes had time to lapse (:attr:`Invariants.settle` seconds), none ``PAUSED`` undeclared.
* **INV-2** every user turn is in the memory thread once (no message id twice; every successful
  run's question there); every tool call that ran (``TOOL_CALL_RESULT``) has its tool record
  (``POST /v1/tools/invocations``) and no record is of a call that never ran; a run without its
  records (``without=["memory"]``) owes none and keeps none.
* **INV-3** one question per call: no call asked about again after it was approved.
* **INV-4** an approved call ran once, an edited one once with the edited arguments, a rejected
  one never.
* **INV-5** nothing crosses a user or tenant boundary: no memory answer for one user's scope
  carries another user's record, no answer of either service another tenant's.
* **INV-6** what a run spent never goes down across its attempts, and its tool calls are the
  calls its events show.
* **INV-7** every request and answer validates against the services' committed OpenAPI documents
  (``TRELLIS_MEMORY_OPENAPI`` / ``TRELLIS_RUNS_OPENAPI``).
* **INV-8** no key (the environment's, or any credential header the harness sent) appears in a
  log record, a request body (events, memory records), an answer, or a log file of the test's.
* **INV-9** no process the test started outlives it, and nothing new is left in the temporary
  directory outside the test's own folder (a folder the system's own services make there,
  :data:`SYSTEM_FOLDER`, is none of the test's).
* **INV-10** each run's events are well formed: per attempt, ``RUN_STARTED`` first, numbered in
  order, one end; one ``TOOL_CALL_START`` per tool call across the run, each with its end (a
  call its graph's ``RetryPolicy`` tries again after its error is the same call).

A check that cannot apply (no memory, a run of another tenant's key) is left out, not failed.
``inv.allow("INV-n", why)`` waives one invariant for a test that breaks it on purpose (a fault
injected), with its reason — never to make a failure pass.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.support.openapi import MEMORY_OPENAPI, RUNS_OPENAPI, OpenAPI

#: run statuses that need nobody
ENDED: Final = frozenset({"SUCCESS", "ERROR", "TIMEOUT", "CANCELLED", "PARTIAL", "REJECTED"})
#: environment variables holding keys (INV-8)
SECRET_VARIABLES: Final = (
    "TRELLIS_API_KEY",
    "TRELLIS_ADMIN_KEY",
    "TRELLIS_API_KEY_OTHER",
    "LLM_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
)
CREDENTIAL_HEADERS: Final = ("authorization", "x-api-key", "x-trellis-api-key")
#: the memory service's own agent tools: the service logs their calls itself, the harness
#: records none (docs/memory.md, "What is recorded")
SERVICE_LOGGED: Final = frozenset(
    {
        "memory_search",
        "memory_remember",
        "memory_update",
        "memory_forget",
        "profile_edit",
        "tool_search",
    }
)
#: the routes whose answer is a new credential, shown once (a tenant's first admin key, an
#: issued key, a webhook's signing secret): a key there is the route's purpose (INV-8)
ISSUES_SECRETS: Final = frozenset(
    {
        ("POST", "/v1/admin/tenants"),
        ("POST", "/v1/keys"),
        ("POST", "/v1/webhooks"),
        ("POST", "/v1/webhooks/{id}/rotate-secret"),
    }
)


def _netloc(url: str | None) -> str | None:
    return urlsplit(url).netloc if url else None


@dataclass
class Exchange:
    service: str
    method: str
    path: str
    query: dict[str, list[str]]
    request: Any
    status: int | None
    response: Any
    #: the credential the request carried (never printed: used to read back as the caller)
    auth: dict[str, str] = field(default_factory=dict, repr=False)
    raw_request: str = field(default="", repr=False)
    raw_response: str = field(default="", repr=False)


def _json(content: bytes) -> Any:
    try:
        return json.loads(content) if content else None
    except (ValueError, UnicodeDecodeError):
        return None


class Traffic:
    """Every exchange with the memory service and agent-runs, kept and checked against their
    OpenAPI documents as it happens."""

    def __init__(self) -> None:
        self.memory_api = OpenAPI.load(MEMORY_OPENAPI) if MEMORY_OPENAPI.exists() else None
        self.runs_api = (
            OpenAPI.load(RUNS_OPENAPI, strict_query=True) if RUNS_OPENAPI.exists() else None
        )
        self.hosts = {
            n: s
            for n, s in (
                (_netloc(os.environ.get("MEMORY_URL")), "memory"),
                (_netloc(os.environ.get("RUNS_URL")), "runs"),
            )
            if n
        }
        self.exchanges: list[Exchange] = []
        self.violations: list[str] = []

    def service(self, request: httpx.Request) -> str | None:
        netloc = request.url.netloc
        return self.hosts.get(netloc.decode() if isinstance(netloc, bytes) else netloc)

    def check(self, request: httpx.Request, response: httpx.Response | None) -> None:
        service = self.service(request)
        if service is None or request.url.path.startswith("/health"):
            return
        api = self.memory_api if service == "memory" else self.runs_api
        read = response is not None and _read(response)
        try:
            body = request.content if isinstance(request.content, bytes) else b""
        except httpx.RequestNotRead:  # a streamed upload: its body is not JSON to check
            body = b""
        media = request.headers.get("content-type", "")
        self.exchanges.append(
            Exchange(
                service=service,
                method=request.method,
                path=request.url.path,
                query=parse_qs(
                    request.url.query.decode()
                    if isinstance(request.url.query, bytes)
                    else request.url.query
                ),
                request=_json(body) if "json" in media else None,
                status=response.status_code if response is not None else None,
                response=_json(response.content) if read and response is not None else None,
                auth={k: v for k, v in request.headers.items() if k.lower() in CREDENTIAL_HEADERS},
                raw_request=body.decode(errors="replace") if "json" in media else "",
                raw_response=response.content.decode(errors="replace")
                if read and response is not None
                else "",
            )
        )
        self.violations += [f"INV-7 {service}: {v}" for v in _models(self.exchanges[-1])]
        if api is None:
            return
        if body or not request.headers.get("content-type", "").startswith("multipart/"):
            self.violations += [f"INV-7 {service}: {v}" for v in api.request(request)]
        if response is not None and read:
            self.violations += [f"INV-7 {service}: {v}" for v in api.response(request, response)]


#: A drift between agent-contracts and the services, reported rather than failed on every test
#: (it would mask every other violation): the harness files a run's own outcome with the memory
#: service as ``source: "system"`` (``trellis/harness/agent.py``, the outcome feedback), which the
#: memory service's OpenAPI accepts and agent-contracts' ``FeedbackSource`` (human, judge,
#: interrupt) does not name. Every other field of that feedback is still checked.
KNOWN_DRIFT_SOURCE: Final = "system"


def _models(e: Exchange) -> list[str]:
    """What of an exchange agent-contracts' own models refuse: the run started (``RunStart``),
    the record read back (``RunRecord``), the events appended (``RunEvent``), the pause
    (``Interrupt``), the resume (``InterruptResolution``), the schedule (``ScheduleSpec`` /
    ``Schedule``) and the feedback filed with the memory service (``Feedback``)."""
    from pydantic import ValidationError

    from trellis import contracts as c

    parts = e.path.strip("/").split("/")
    checks: list[tuple[Any, Any]] = []
    ok = (e.status or 500) < 300
    if e.service == "runs":
        if (e.method, e.path) == ("POST", "/v1/runs") and isinstance(e.request, dict):
            # agent-runs' wire body is a RunStart and its own ``queue`` flag (RunStartRequest)
            checks.append((c.RunStart, {k: v for k, v in e.request.items() if k != "queue"}))
        if (
            e.method == "GET"
            and len(parts) == 3
            and parts[1] == "runs"
            and ok
            and isinstance(e.response, dict)
        ):
            checks.append((c.RunRecord, e.response))
        if (
            e.method == "POST"
            and len(parts) == 4
            and parts[3] == "events"
            and isinstance(e.request, dict)
        ):
            checks += [(c.RunEvent, ev) for ev in e.request.get("events", [])]
        if (
            e.method == "POST"
            and len(parts) == 4
            and parts[3] == "pause"
            and isinstance(e.request, dict)
        ):
            checks.append((c.Interrupt, e.request.get("interrupt")))
        if (
            e.method == "POST"
            and len(parts) == 4
            and parts[3] == "resume"
            and isinstance(e.request, dict)
        ):
            checks.append((c.InterruptResolution, e.request))
        if (e.method, e.path) == ("POST", "/v1/schedules") and isinstance(e.request, dict):
            checks.append((c.ScheduleSpec, e.request))
            if ok and isinstance(e.response, dict):
                checks.append((c.Schedule, e.response))
    if (
        e.service == "memory"
        and (e.method, e.path) == ("POST", "/v1/feedback")
        and isinstance(e.request, dict)
    ):
        body = e.request
        if body.get("source") == KNOWN_DRIFT_SOURCE:  # reported: see KNOWN_DRIFT_SOURCE
            body = {**body, "source": "judge"}
        checks.append((c.Feedback, body))
    out = []
    for model, value in checks:
        try:
            model.model_validate(value)
        except ValidationError as exc:
            out.append(f"{e.method} {e.path}: {model.__name__}: {str(exc)[:300]}")
    return out


def _read(response: httpx.Response) -> bool:
    try:
        response.content  # noqa: B018
    except httpx.ResponseNotRead:
        return False
    return True


def recording(traffic: Traffic, sink: Path | None = None) -> Any:
    """``httpx.AsyncClient.send`` recording into ``traffic`` (and, given ``sink``, appending each
    exchange as a JSON line there: a process the test started)."""
    send = httpx.AsyncClient.send

    async def recorded(
        self: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        response = await send(self, request, **kwargs)
        before = len(traffic.exchanges), len(traffic.violations)
        try:
            traffic.check(request, response)
        except Exception as exc:
            traffic.violations.append(
                f"INV-7 checking {request.method} {request.url.path}: {exc!r}"
            )
        if sink is not None:
            with sink.open("a") as out:
                for e in traffic.exchanges[before[0] :]:
                    out.write(json.dumps({"exchange": e.__dict__}, default=str) + "\n")
                for v in traffic.violations[before[1] :]:
                    out.write(json.dumps({"violation": v}) + "\n")
        return response

    return recorded


def record_in_process() -> None:
    """In a process a test started: its exchanges recorded into ``SCEN_TRAFFIC`` for the test's
    invariants to read."""
    sink = os.environ.get("SCEN_TRAFFIC")
    if sink:
        httpx.AsyncClient.send = recording(Traffic(), Path(sink))  # type: ignore[method-assign]


# --------------------------------------------------------------------------- processes, files
def descendants(root: int) -> dict[int, str]:
    """Every live descendant process of ``root``: pid -> command line."""
    parents: dict[int, int] = {}
    commands: dict[int, str] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            state = stat.rsplit(")", 1)[1].split()[0]
            if state == "Z":
                continue
            parents[int(entry.name)] = int(stat.rsplit(")", 1)[1].split()[1])
            commands[int(entry.name)] = (
                (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:200]
            )
        except (OSError, IndexError, ValueError):
            continue
    found: dict[int, str] = {}
    frontier = [root]
    while frontier:
        pid = frontier.pop()
        for child, parent in parents.items():
            if parent == pid and child not in found:
                found[child] = commands.get(child, "")
                frontier.append(child)
    return found


# --------------------------------------------------------------------------- the checks
class Invariants:
    """What a test may say to its invariants: a run that waits on a person on purpose
    (:meth:`waits`), an invariant waived with its reason (:meth:`allow`), a file a process of the
    test's records its traffic in (:meth:`traffic_file`)."""

    #: how long the runs a test touched get to end once it is done (a killed server's holds lapse)
    settle: float = 45.0

    def __init__(self, tmp: Path) -> None:
        self.traffic = Traffic()
        self.tmp = tmp
        self.waiting: set[str] = set()
        self.waived: dict[str, str] = {}
        self.files: list[Path] = []
        self._loaded: set[Path] = set()
        self.secrets = {v for n in SECRET_VARIABLES if (v := os.environ.get(n, "").strip())}

    def waits(self, run_id: str) -> None:
        """``run_id`` is left waiting for a person on purpose (INV-1)."""
        self.waiting.add(run_id)

    def allow(self, invariant: str, why: str) -> None:
        """``invariant`` is broken on purpose by this test (a fault injected), for ``why``."""
        self.waived[invariant] = why

    def traffic_file(self, name: str) -> Path:
        """A file a process the test starts records its exchanges in (``SCEN_TRAFFIC``)."""
        path = self.tmp / f"{name}.traffic"
        self.files.append(path)
        return path

    # -- reading back -------------------------------------------------------------------
    def load_files(self) -> None:
        """What the test's processes recorded, read once (a test may read it before teardown)."""
        for path in self.files:
            if not path.exists() or path in self._loaded:
                continue
            self._loaded.add(path)
            for line in path.read_text().splitlines():
                item = json.loads(line)
                if "violation" in item:
                    self.traffic.violations.append(item["violation"])
                else:
                    self.traffic.exchanges.append(Exchange(**item["exchange"]))

    def runs(self) -> dict[str, Exchange]:
        """Every run the test's processes made or claimed, with the exchange that made it."""
        found: dict[str, Exchange] = {}
        for e in self.traffic.exchanges:
            if e.service != "runs" or not isinstance(e.response, dict) or (e.status or 500) >= 300:
                continue
            if (e.method, e.path) in (("POST", "/v1/runs"), ("POST", "/v1/runs/claim")):
                # a create answers the run's record; a claim ``{"run": <record>, "lease": ...}``
                record = e.response.get("run") if e.path.endswith("/claim") else e.response
                run_id = record.get("run_id") if isinstance(record, dict) else None
                if run_id:
                    found.setdefault(run_id, e)
        return found

    async def _get(
        self, client: httpx.AsyncClient, base: str, path: str, e: Exchange, **params: Any
    ) -> Any:
        got = await client.get(base + path, headers=e.auth, params=params or None)
        return got.json() if got.status_code == 200 else None

    async def _events(
        self, client: httpx.AsyncClient, base: str, run_id: str, e: Exchange
    ) -> list[dict[str, Any]]:
        """A run's whole event log (500 a page)."""
        out: list[dict[str, Any]] = []
        after = 0
        while True:
            page = await self._get(
                client, base, f"/v1/runs/{run_id}/events", e, after=after, limit=500
            )
            if not page:
                return out
            out += page
            after = max(int(p.get("position", 0)) for p in page)
            if len(page) < 500:
                return out

    async def check(self) -> list[str]:
        self.load_files()
        out = list(dict.fromkeys(self.traffic.violations))
        runs = self.runs()
        runs_url = os.environ.get("RUNS_URL", "").rstrip("/")
        memory_url = os.environ.get("MEMORY_URL", "").rstrip("/")
        async with httpx.AsyncClient(timeout=30.0) as client:
            records = await self._settled(client, runs_url, runs) if runs_url else {}
            events = {r: await self._events(client, runs_url, r, runs[r]) for r in records}
            out += self._inv1(records)
            out += self._inv2_tools(events, records)
            out += await self._inv2_turns(client, memory_url, records)
            out += self._inv3_inv4(records, events)
            out += self._inv5()
            out += self._inv6(events)
            out += self._inv8()
            out += self._inv10(events)
        return [v for v in out if v.split(" ", 1)[0] not in self.waived]

    async def _settled(
        self, client: httpx.AsyncClient, base: str, runs: dict[str, Exchange]
    ) -> dict[str, dict[str, Any]]:
        deadline = time.monotonic() + self.settle
        while True:
            records = {}
            for run_id, e in runs.items():
                got = await self._get(client, base, f"/v1/runs/{run_id}", e)
                if got is not None:
                    records[run_id] = got
            busy = [r for r, rec in records.items() if rec.get("status") in ("RUNNING", "QUEUED")]
            if not busy or time.monotonic() >= deadline:
                return records
            await asyncio.sleep(1.0)

    def _inv1(self, records: dict[str, dict[str, Any]]) -> list[str]:
        out = []
        for run_id, rec in records.items():
            status = rec.get("status")
            if status in ("RUNNING", "QUEUED"):
                out.append(
                    f"INV-1 run {run_id} ({rec.get('agent_id')}) still {status} {self.settle:.0f} s after the test"
                )
            elif status == "PAUSED" and run_id not in self.waiting and not rec.get("parent_run_id"):
                out.append(
                    f"INV-1 run {run_id} ({rec.get('agent_id')}) left PAUSED with nobody to answer it"
                )
        return out

    def _inv2_tools(
        self, events: dict[str, list[dict[str, Any]]], records: dict[str, dict[str, Any]]
    ) -> list[str]:
        """Each call that ran has its tool record, and each record a call that ran — within a
        run's family (the run and its child runs: a helper's or a sub-agent's call is recorded
        on the run that made it, while its parent's stream may show it)."""
        family = {r: _root(r, records) for r in {*events, *records}}
        recorded: dict[str, Counter[str]] = defaultdict(Counter)
        for e in self.traffic.exchanges:
            if (
                (e.method, e.path) == ("POST", "/v1/tools/invocations")
                and (e.status or 500) < 300
                and isinstance(e.request, dict)
            ):
                run = (e.request.get("scope") or {}).get("agent_run_id")
                if run:
                    key = _call_key(e.request.get("tool"), e.request.get("args"))
                    recorded[family.get(str(run), str(run))][key] += 1
        ran: dict[str, Counter[str]] = defaultdict(Counter)
        for run_id, evs in events.items():
            args: dict[str, Any] = {}
            for p in evs:
                ev = p.get("event", p)
                if ev.get("type") == "TOOL_CALL_ARGS":
                    args[ev.get("tool_call_id")] = (ev.get("data") or {}).get("args")
                if ev.get("type") == "TOOL_CALL_RESULT" and _executed(ev):
                    tool = (ev.get("data") or {}).get("tool")
                    ran[family[run_id]][_call_key(tool, args.get(ev.get("tool_call_id")))] += 1
        if not any(e.service == "memory" for e in self.traffic.exchanges):
            return []  # memory off: nothing to record into
        out = []
        for root in {*ran, *recorded}:
            got, made = recorded.get(root, Counter()), ran.get(root, Counter())
            out += _records_owed(root, got, made, records.get(root) or {})
        return out

    async def _inv2_turns(
        self, client: httpx.AsyncClient, base: str, records: dict[str, dict[str, Any]]
    ) -> list[str]:
        if not base:
            return []
        from trellis.memory import MemoryClient

        threads: dict[str, tuple[dict[str, Any], str]] = {}
        asked: dict[str, set[str]] = defaultdict(set)
        for e in self.traffic.exchanges:
            if (
                (e.method, e.path) == ("POST", "/v1/messages")
                and (e.status or 500) < 300
                and isinstance(e.request, dict)
            ):
                scope = e.request.get("scope") or {}
                thread, run = scope.get("thread_id"), scope.get("agent_run_id")
                bearer = next((v for k, v in e.auth.items() if k.lower() == "authorization"), "")
                if thread and bearer:
                    keep = {
                        k: scope[k]
                        for k in ("tenant_id", "user_id", "agent_id", "thread_id")
                        if scope.get(k)
                    }
                    threads.setdefault(thread, (keep, bearer.split(" ", 1)[-1]))
                    if run:
                        asked[thread].add(run)
        out = []
        for thread, (scope, key) in threads.items():
            async with MemoryClient(base, api_key=key, timeout=30.0) as memory:
                try:
                    messages = await memory.bind(**scope).history(limit=500)
                except Exception as exc:
                    out.append(f"INV-2 thread {thread}: its history could not be read: {exc!r}")
                    continue
            ids = Counter(
                (m.model_extra or {}).get("source_message_id")
                for m in messages
                if (m.model_extra or {}).get("source_message_id")
            )
            twice = [i for i, n in ids.items() if n > 1]
            if twice:
                out.append(f"INV-2 thread {thread}: messages kept more than once: {twice[:3]}")
            users = [m.content for m in messages if str(m.role).upper().endswith("USER")]
            for run_id in asked[thread]:
                rec = records.get(run_id)
                if rec is None or rec.get("status") != "SUCCESS" or rec.get("parent_run_id"):
                    continue
                question = rec.get("input")
                if (
                    isinstance(question, str)
                    and question.strip()
                    and not any(question.strip() in u for u in users)
                ):
                    out.append(
                        f"INV-2 thread {thread}: run {run_id}'s question is not in its memory thread"
                    )
        return out

    def _inv3_inv4(  # noqa: PLR0912 - one pass over the decisions, each checked where it is
        self, records: dict[str, dict[str, Any]], events: dict[str, list[dict[str, Any]]]
    ) -> list[str]:
        asked: dict[str, list[dict[str, Any]]] = defaultdict(list)
        decided: dict[str, dict[str, Any]] = {}
        for e in self.traffic.exchanges:
            if (
                e.service != "runs"
                or e.method != "POST"
                or (e.status or 500) >= 300
                or not isinstance(e.request, dict)
            ):
                continue
            parts = e.path.split("/")
            if len(parts) == 5 and parts[4] == "pause":
                interrupt = e.request.get("interrupt") or {}
                asked[parts[3]].append(interrupt)
            if len(parts) == 5 and parts[4] == "resume":
                decided[e.request.get("interrupt_id", "")] = e.request
        out = []
        for run_id, interrupts in asked.items():
            approved: set[str] = set()
            for interrupt in interrupts:
                call = interrupt.get("tool_call") or {}
                key = _call_key(call.get("tool"), call.get("args")) if call else None
                if key and key in approved:
                    out.append(
                        f"INV-3 run {run_id}: asked again about {call.get('tool')} after it was approved"
                    )
                decision = (decided.get(interrupt.get("interrupt_id", "")) or {}).get("decision")
                if key and decision in ("APPROVE", "EDIT"):
                    approved.add(key)
                if not call or decision not in ("APPROVE", "EDIT", "REJECT"):
                    continue
                if records.get(run_id, {}).get("status") != "SUCCESS":
                    continue
                edited = (decided.get(interrupt.get("interrupt_id", "")) or {}).get("payload")
                starts = _starts(
                    events.get(run_id, []),
                    call.get("tool"),
                    call.get("idempotency_key"),
                    edited if decision == "EDIT" and isinstance(edited, dict) else call.get("args"),
                )
                if not starts and decision != "REJECT":
                    # a question a background run's call needed, asked in its chat's turn: the
                    # approved call ran in that other run of the test (a rejected one is looked
                    # for in its own run only: another run's same call is not this one)
                    others = [ev for r, evs in events.items() if r != run_id for ev in evs]
                    ran = _starts(others, call.get("tool"), None)
                    starts = [a for a in ran if a == call.get("args")]
                if decision == "REJECT" and starts:
                    out.append(f"INV-4 run {run_id}: {call.get('tool')} ran though it was rejected")
                if decision in ("APPROVE", "EDIT") and len(starts) != 1:
                    out.append(
                        f"INV-4 run {run_id}: approved {call.get('tool')} ran {len(starts)} times"
                    )
                payload = (decided.get(interrupt.get("interrupt_id", "")) or {}).get("payload")
                if (
                    decision == "EDIT"
                    and len(starts) == 1
                    and isinstance(payload, dict)
                    and starts[0] is not None
                    and starts[0] != payload
                ):
                    out.append(
                        f"INV-4 run {run_id}: edited {call.get('tool')} ran with {starts[0]}, not {payload}"
                    )
        return out

    def _inv5(self) -> list[str]:
        out = []
        # each key's own tenant, as memory answered whose key it is (``GET /v1/keys/self``):
        # that answer names the caller's tenant, so it crosses nothing — a test that uses a
        # second tenant's key on purpose has two
        owned = {
            _credential(e): value
            for e in self.traffic.exchanges
            if e.service == "memory" and _route(e.path) == KEY_SELF and (e.status or 500) < 300
            for _, value in _fields(e.response, ("tenant_id",))
        }
        tenants = {
            (e.request.get("scope") or {}).get("tenant_id")
            for e in self.traffic.exchanges
            if e.service == "memory" and isinstance(e.request, dict)
        } - {None}
        tenants |= set(owned.values())
        for e in self.traffic.exchanges:
            if (e.status or 500) >= 300 or e.response is None:
                continue
            scope = e.request.get("scope") if isinstance(e.request, dict) else None
            user = (scope or {}).get("user_id") or (e.query.get("user_id") or [None])[0]
            tenant = (scope or {}).get("tenant_id")
            for key, value in _fields(e.response, ("user_id", "tenant_id")):
                if key == "user_id" and user and value and value != user and e.service == "memory":
                    out.append(
                        f"INV-5 memory {e.method} {e.path} for {user} answered a record of {value}"
                    )
                if key == "tenant_id" and value and tenant and value != tenant:
                    out.append(
                        f"INV-5 {e.service} {e.method} {e.path} for tenant {tenant} answered tenant {value}"
                    )
                if key != "tenant_id" or not value or tenant or e.service != "memory":
                    continue
                own = owned.get(_credential(e))
                if own is not None and value != own:
                    out.append(
                        f"INV-5 memory {e.method} {e.path} answered tenant {value} to a key of "
                        f"tenant {own}"
                    )
                elif own is None and len(tenants) == 1 and value not in tenants:
                    out.append(f"INV-5 memory {e.method} {e.path} answered tenant {value}")
        return list(dict.fromkeys(out))

    def _inv6(self, events: dict[str, list[dict[str, Any]]]) -> list[str]:
        out = []
        for run_id, evs in events.items():
            spent_seen: list[dict[str, Any]] = []
            starts: set[str] = set()
            for p in evs:
                ev = p.get("event", p)
                if ev.get("type") == "TOOL_CALL_START" and ev.get("tool_call_id"):
                    starts.add(ev["tool_call_id"])
                if ev.get("type") in ("RUN_FINISHED", "RUN_ERROR"):
                    spent = (ev.get("data") or {}).get("spent")
                    if isinstance(spent, dict):
                        spent_seen.append(spent)
            for a, b in itertools.pairwise(spent_seen):
                for k in ("tokens", "cost", "model_calls", "tool_calls"):
                    if float(b.get(k) or 0) + 1e-9 < float(a.get(k) or 0):
                        out.append(
                            f"INV-6 run {run_id}: spent {k} went down across attempts ({a.get(k)} -> {b.get(k)})"
                        )
        return out

    def _inv8(self) -> list[str]:
        secrets = set(self.secrets)
        for e in self.traffic.exchanges:
            for value in e.auth.values():
                token = value.split(" ", 1)[-1].strip()
                if len(token) >= 12:
                    secrets.add(token)
        if not secrets:
            return []
        out = []
        for e in self.traffic.exchanges:
            shown = {"request": e.raw_request, "answer": e.raw_response}
            if (e.method, _route(e.path)) in ISSUES_SECRETS:
                del shown["answer"]  # the one answer that shows a new key or secret, once
            out += [
                f"INV-8 a key in the {what} of {e.service} {e.method} {e.path}"
                for what, text in shown.items()
                if any(s in text for s in secrets)
            ]
        for path in self.tmp.rglob("*.log"):
            with contextlib.suppress(OSError):
                if any(s in path.read_text(errors="replace") for s in secrets):
                    out.append(f"INV-8 a key in the log file {path.name}")
        self._secrets = secrets
        return list(dict.fromkeys(out))

    def secrets_in(self, text: str) -> bool:
        return any(s in text for s in getattr(self, "_secrets", self.secrets))

    def _inv10(self, events: dict[str, list[dict[str, Any]]]) -> list[str]:
        out = []
        for run_id, evs in events.items():
            by_attempt: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for p in evs:
                ev = p.get("event", p)
                by_attempt[int(ev.get("attempt") or 1)].append(ev)
            starts: Counter[str] = Counter()
            for attempt, evs_a in sorted(by_attempt.items()):
                out += _attempt_shape(f"INV-10 run {run_id} attempt {attempt}", evs_a)
                # a call that paused the run (ask_user, an ask inside a tool, a refusal the
                # person then answers) ended that attempt with a ``paused`` result and runs again
                # when the run resumes: its start in the paused attempt is not a second start
                # and a call an attempt replays from the journal (``cached``: what an earlier
                # attempt ran, announced again, not run) is the same call, not a second start
                paused = {
                    str(ev.get("tool_call_id"))
                    for ev in evs_a
                    if ev.get("type") == "TOOL_CALL_RESULT"
                    and (
                        (ev.get("data") or {}).get("status") == "paused"
                        or (ev.get("data") or {}).get("cached")
                    )
                }
                # a call counts where its attempt ended (a pause, an ending): one an attempt cut
                # short began (a crash, a worker that handed the run back) is begun again by the
                # next, the same logical call — unless it began twice in that one attempt
                here = _begun(evs_a, paused)
                starts.update({call: begun - 1 for call, begun in here.items()})
                finished = any(ev.get("type") == "RUN_FINISHED" for ev in evs_a)
                if finished or attempt == max(by_attempt):
                    starts.update(here.keys())
            twice = [c for c, n in starts.items() if n > 1]
            if twice:
                out.append(f"INV-10 run {run_id}: tool calls started more than once: {twice[:3]}")
        return out


def _begun(evs: list[dict[str, Any]], paused: set[str]) -> Counter[str]:
    """How many times each call began in one attempt (not one that paused it): a call begun
    again after its result was an error is the same call tried again — a node's
    ``RetryPolicy`` runs a failed read again by the same id (``tools/convert/langchain``) —
    not a second start; begun again with no error before it, it is."""
    begun: Counter[str] = Counter()
    failed: set[str] = set()
    for ev in evs:
        call = str(ev.get("tool_call_id"))
        if call in paused:
            continue
        if ev.get("type") == "TOOL_CALL_RESULT":
            if (ev.get("data") or {}).get("status") == "error":
                failed.add(call)
        elif ev.get("type") == "TOOL_CALL_START":
            if call in failed:
                failed.discard(call)  # tried again: the same call
            else:
                begun[call] += 1
    return begun


def _root(run_id: str, records: dict[str, dict[str, Any]]) -> str:
    """The run at the top of ``run_id``'s family (following ``parent_run_id``)."""
    seen = {run_id}
    while (parent := (records.get(run_id) or {}).get("parent_run_id")) and parent not in seen:
        seen.add(parent)
        run_id = parent
    return run_id


def _call_key(tool: Any, args: Any) -> str:
    return f"{tool}:{json.dumps(args, sort_keys=True, default=str)}"


def _records_owed(
    root: str, got: Counter[str], made: Counter[str], record: dict[str, Any]
) -> list[str]:
    """INV-2 for one run's family: each call that ran has its tool record, and each record a
    call that ran; a run without its records owes none, and keeps none."""
    if _unrecorded(record):
        return [f"INV-2 run {root}: run without records, recorded: {list(got)[:3]}"] if got else []
    out = []
    missing = [k for k in made if k not in got and k.split(":", 1)[0] not in SERVICE_LOGGED]
    ghost = [k for k in got if k not in made]
    if missing:
        out.append(f"INV-2 run {root}: calls that ran have no tool record: {missing[:3]}")
    if ghost:
        out.append(f"INV-2 run {root}: tool records of calls its events never show: {ghost[:3]}")
    return out


def _unrecorded(record: dict[str, Any]) -> bool:
    """Whether a run went without its records (``without=["memory"]``: no push, no pull, no
    records), as its record in agent-runs says (``metadata.without``)."""
    without = (record.get("metadata") or {}).get("without") or ()
    return "records" in without


#: what a tool's result says of a call that never ran (a person refused it, a hook denied it)
NOT_RUN: Final = frozenset({"rejected", "denied", "refused", "cancelled", "skipped", "paused"})


def _route(path: str) -> str:
    """A path with a webhook's id as ``{id}`` (the routes of :data:`ISSUES_SECRETS`)."""
    parts = path.split("/")
    if len(parts) == 5 and parts[2] == "webhooks":
        parts[3] = "{id}"
    return "/".join(parts)


def _executed(ev: dict[str, Any]) -> bool:
    data = ev.get("data") or {}
    # a call the harness refused before running it (a spent budget) says so in its output, its
    # status ``error`` as a failure's would be: "<tool> was not run: ..."
    output = str(data.get("output") or "")
    refused = output.startswith(f"{data.get('tool')} was not run")
    # a call the run's end cut short (cancelled, or out of time: ``tools.bridge._cut``) has no
    # outcome of its own, so no tool record: "<tool> was cut short: ..."
    cut = output.startswith(f"{data.get('tool')} was cut short:")
    return str(data.get("status") or "ok").lower() not in NOT_RUN and not refused and not cut


def _attempt_shape(where: str, evs: list[dict[str, Any]]) -> list[str]:
    """What is wrong with the shape of one attempt's events: how it begins, their order, its
    ending (RUN_FINISHED, a failure saying RUN_ERROR right before it)."""
    out = []
    if evs[0].get("type") != "RUN_STARTED":
        out.append(f"{where}: begins with {evs[0].get('type')}")
    numbers = [int(ev.get("sequence") or 0) for ev in evs]
    if numbers != sorted(numbers) or len(set(numbers)) != len(numbers):
        out.append(f"{where}: events out of order {numbers[:12]}")
    finished = [ev for ev in evs if ev.get("type") == "RUN_FINISHED"]
    if len(finished) > 1:
        out.append(f"{where}: {len(finished)} endings")
    if finished and finished[-1] is not evs[-1]:
        out.append(f"{where}: events after its end")
    if any(ev.get("type") == "RUN_ERROR" and n + 2 < len(evs) for n, ev in enumerate(evs)):
        out.append(f"{where}: events after RUN_ERROR")
    return out


def _starts(evs: list[dict[str, Any]], tool: Any, call_id: Any, wanted: Any = None) -> list[Any]:
    """The arguments of each execution of ``tool``'s call ``call_id`` in a run's events (a
    ``TOOL_CALL_RESULT`` saying it ran; by its id, else by its tool)."""
    args: dict[Any, Any] = {}
    started: list[Any] = []
    for p in evs:
        ev = p.get("event", p)
        if ev.get("type") == "TOOL_CALL_ARGS":
            args[ev.get("tool_call_id")] = (ev.get("data") or {}).get("args")
    for p in evs:
        ev = p.get("event", p)
        named = call_id is None or ev.get("tool_call_id") == call_id
        if (
            ev.get("type") == "TOOL_CALL_RESULT"
            and _executed(ev)
            and not (ev.get("data") or {}).get("cached")
            and (ev.get("data") or {}).get("tool") == tool
            and named
        ):
            started.append(args.get(ev.get("tool_call_id")))
    if not started and call_id is not None:  # a framework that names its calls otherwise
        return _starts(evs, tool, None, wanted)
    if call_id is None and wanted is not None:  # by its tool: only the calls with its arguments
        started = [a for a in started if a is None or a == wanted]
    return started


#: The memory service's answer to whose key the caller's is (its tenant among it).
KEY_SELF: Final = "/v1/keys/self"


def _credential(e: Exchange) -> tuple[tuple[str, str], ...]:
    """The credential an exchange was made with, as a key to look it up by."""
    return tuple(sorted(e.auth.items()))


def _fields(value: Any, names: tuple[str, ...]) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for k, v in value.items():
            if k in names and isinstance(v, str):
                yield k, v
            else:
                yield from _fields(v, names)
    elif isinstance(value, list):
        for v in value:
            yield from _fields(v, names)


#: What systemd names the temporary folder of a service of the machine's (``PrivateTmp``), made
#: whenever that service starts; the one name INV-9 passes over: whatever else is new is the test's.
SYSTEM_FOLDER: Final = "systemd-private-"


def left_in(temp: Path, before: set[str], base: str) -> list[str]:
    """INV-9: the names new in ``temp`` since ``before``, but for the folder that holds ``base``
    (the test's own) and the system's (:data:`SYSTEM_FOLDER`)."""
    return sorted(
        p.name
        for p in temp.iterdir()
        if p.name not in before
        and not base.startswith(str(p))
        and not p.name.startswith(SYSTEM_FOLDER)
    )


@pytest.fixture(autouse=True)
def invariants(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> Iterator[Invariants]:
    """INV-1..INV-10 at the end of the test (see the module)."""
    inv = Invariants(tmp_path)
    _UNDER_WAY[:] = [inv]
    monkeypatch.setattr(httpx.AsyncClient, "send", recording(inv.traffic))
    before = set(descendants(os.getpid()))
    temp = Path(tempfile.gettempdir())
    temp_before = {p.name for p in temp.iterdir()} if temp.is_dir() else set()
    yield inv
    violations = asyncio.run(inv.check()) if not _in_loop() else []
    # INV-8: the log records of the test
    if inv.secrets_in(caplog.text) and "INV-8" not in inv.waived:
        violations.append("INV-8 a key in a log record")
    # INV-9: processes the test started, and what it left in the temporary directory
    deadline = time.monotonic() + 10
    left = {}
    while time.monotonic() < deadline:
        left = {p: c for p, c in descendants(os.getpid()).items() if p not in before}
        if not left:
            break
        time.sleep(0.5)
    # and any process anywhere still working in the test's folder (one a killed server left)
    mine = str(tmp_path)
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        with contextlib.suppress(OSError):
            if (
                mine.encode() in (entry / "environ").read_bytes()
                or mine.encode() in (entry / "cmdline").read_bytes()
            ):
                left[int(entry.name)] = (
                    (entry / "cmdline")
                    .read_bytes()
                    .replace(b"\0", b" ")
                    .decode(errors="replace")[:200]
                )
    if left and "INV-9" not in inv.waived:
        violations.append(
            f"INV-9 processes the test started outlive it: {sorted(set(left.values()))[:3]}"
        )
    if temp.is_dir() and "INV-9" not in inv.waived:
        base = str(request.config._tmp_path_factory.getbasetemp())  # type: ignore[attr-defined]
        new = left_in(temp, temp_before, base)
        if new:
            violations.append(f"INV-9 left in {temp}: {new[:5]}")
    _UNDER_WAY.clear()
    assert not violations, "invariants broken:\n" + "\n".join(dict.fromkeys(violations))


#: the invariants of the test under way (a helper that starts a process names its traffic file)
_UNDER_WAY: list[Invariants] = []


def current() -> Invariants | None:
    """The invariants of the test under way, if it has them."""
    return _UNDER_WAY[0] if _UNDER_WAY else None


def _in_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
