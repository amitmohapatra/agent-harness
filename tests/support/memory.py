"""The memory service's HTTP API, as far as the harness uses it, in process.

Tests talk to it through the real SDK (``FakeMemoryService.client()`` is a ``MemoryClient`` on
an ``httpx.MockTransport``), so what the harness sends and reads is exactly what the SDK sends
and reads. Request and response shapes, statuses and error documents are the service's — and
checked: every request and every answer is validated against the service's committed
``docs/openapi.json`` (``violations``; ``tests/conftest.py`` fails a test that has any). Every
request lands in ``calls``; the answers are whatever a test sets, and a test can make any call
fail the ways the service fails (a status with its problem document, a timeout, garbage).
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import httpx

from tests.support.openapi import MEMORY_OPENAPI, OpenAPI
from trellis.harness import chats
from trellis.harness.agent import answering_note, asking_notes, background_note
from trellis.memory import MemoryClient

URL: Final = "http://memory.test"
#: When everything the fake stores was stored.
NOW: Final = "2026-10-01T00:00:00Z"
#: The toolbox the service hints tools for (the memory service's ``TOOL_HINTS_MIN``); the
#: learned skills come back for any toolbox.
HINTS_MIN_TOOLS: Final = 5
#: The memory service's committed OpenAPI document: every request the harness sends and every
#: answer this fake gives is checked against it (``FakeMemoryService.violations``).
CONTRACT: Final = OpenAPI.load(MEMORY_OPENAPI)
#: Every fake made, so a test's fakes can be checked when it ends (``tests/conftest.py``).
MADE: list[FakeMemoryService] = []

#: The service's agent tools exactly as it lists them (its ``AgentTools.specs()``: names,
#: descriptions, lean input schemas), committed beside this module.
AGENT_TOOLS: Final[list[dict[str, Any]]] = json.loads(
    (Path(__file__).with_name("memory_agent_tools.json")).read_text()
)
#: The memory tools' names, in the service's order.
MEMORY_TOOLS: Final = [t["name"] for t in AGENT_TOOLS]
#: The status each route answers a success with, where it is not 200.
CREATED: Final = {
    "messages": 202,
    "record_tool": 202,
    "add_document": 202,
    "remember": 201,
    "forget": 204,
}

#: (method, path pattern) -> the name a call is filed under
ROUTES: Final = [
    ("GET", r"/v1/keys/self", "key"),
    ("POST", r"/v1/context", "context"),
    ("GET", r"/v1/agent-tools", "agent_tools"),
    ("POST", r"/v1/agent-tools/(?P<name>[^/]+)", "call_agent_tool"),
    ("POST", r"/v1/tools/hints", "tool_hints"),
    ("POST", r"/v1/tools/invocations", "record_tool"),
    ("POST", r"/v1/feedback", "feedback"),
    ("GET", r"/v1/feedback", "feedback_list"),
    ("POST", r"/v1/verify", "verify"),
    ("POST", r"/v1/messages", "messages"),
    ("GET", r"/v1/tools", "catalog"),
    ("GET", r"/v1/tools/approval-suggestions", "suggestions"),
    ("POST", r"/v1/tools/approval-suggestions/(?P<suggestion_id>[^/]+)/accept", "accept"),
    ("PUT", r"/v1/tools/catalog", "put_catalog"),
    ("PUT", r"/v1/agents/model-key", "model_key"),
    ("GET", r"/v1/tool-permissions", "permissions"),
    ("PUT", r"/v1/tool-permissions", "allow_tool"),
    ("POST", r"/v1/documents", "add_document"),
    ("GET", r"/v1/documents/(?P<document_id>[^/]+)", "document"),
    ("POST", r"/v1/memories", "remember"),
    ("GET", r"/v1/memories", "list_memories"),
    ("DELETE", r"/v1/memories/(?P<memory_id>[^/]+)", "forget"),
    ("POST", r"/v1/memories/(?P<memory_id>[^/]+)/supersede", "supersede"),
    ("POST", r"/v1/recall", "recall"),
    ("GET", r"/v1/threads/(?P<thread_id>[^/]+)/messages", "thread_messages"),
    ("GET", r"/v1/messages/(?P<message_id>[^/]+)", "message"),
]


#: The harness's own read of the user's previous conversation, as it reaches the service.
HARNESS_READ: Final = {
    "query": chats.LAST_SAID,
    "kinds": ["message"],
    "order": "newest",
    "said_by": "user",
    "k": chats.PREVIOUS_READ,
}


def pushed(context: str, *, asks: bool = False) -> str:
    """The memory context as the harness pushes it: the service's, then the note on what
    memory is and the note on answering from its memories (when it carries them), then the
    asking notes — when to ask only for a run offered ``ask_user`` (``asks``)."""
    asking = asking_notes(context, asks_user=asks, offers=asks)
    parts = (context, background_note(context), answering_note(context), asking)
    return "\n\n".join(part for part in parts if part)


@dataclass(frozen=True)
class Call:
    name: str
    scope: dict[str, Any]
    body: Any
    idempotency_key: str | None
    #: the path's parameters (a tool name)
    path: dict[str, str]
    query: httpx.QueryParams


@dataclass
class FakeMemoryService:
    context_text: str = "The user prefers email."
    #: the ids of the memories the context shows (the prompt form's ``memory_ids``)
    shown: list[str] = field(default_factory=lambda: ["mem_1", "mem_2"])
    #: what the context says about its evidence (COMPLETE, INCOMPLETE, INSUFFICIENT)
    evidence_status: str = "COMPLETE"
    #: the parts the context says it was answered without at its deadline (absent: none)
    missing_sections: list[str] = field(default_factory=list)
    #: what ``GET /v1/keys/self`` says about the key
    tenant: str | None = "acme"
    role: str = "service"
    #: the catalog by tool name: risk / approve_when / annotations / side_effects
    catalog: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: the approval suggestions learned (as the service answers them, plus the ``rule`` an
    #: accepted one writes into its tool's ``approve_when``)
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    #: tool-hint candidates (names), in rank order; ``None``: the first available one
    candidates: list[str] | None = None
    #: the context answers without a ``tools`` field at all
    omit_candidates: bool = False
    #: the "Learned skills for this task" lines the context carries for an agent with tools
    learned_skills: str = ""
    #: candidates for a particular task, over ``candidates``
    candidates_for: dict[str, list[str]] = field(default_factory=dict)
    #: the best candidate's confidence in the context (each next one 0.1 less)
    top_confidence: float = 0.9
    #: the hinted tools the context's ``## Tools`` section names (``None``: every one): the
    #: service names a tool there only when it has more to say of it (its arguments, a gap)
    said_tools: list[str] | None = None
    #: the claims ``/v1/verify`` finds, and how many of them the evidence does not support
    claims: int = 5
    unsupported: int = 1
    #: the items of the context the claims were checked against
    evidence: int = 3
    #: the memories the supported claims rest on (``/v1/verify``'s ``evidence_ids``; the
    #: service cites the ``mem_`` ones in the judge's verdict on the run)
    cited: list[str] = field(default_factory=lambda: ["mem_7", "chk_3", "mem_9"])
    #: names of the calls that answer 503 (DEPENDENCY_UNAVAILABLE)
    fail: set[str] = field(default_factory=set)
    #: names of the calls that answer 503 this many times, then succeed
    fail_times: dict[str, int] = field(default_factory=dict)
    #: names of the calls that fail another way: an HTTP status (its problem document, with
    #: ``Retry-After`` on a 429/503), ``"timeout"`` (no answer in time) or ``"malformed"`` (a
    #: 200 whose body is not JSON)
    failures: dict[str, int | str] = field(default_factory=dict)
    #: names of the calls the service's request deadline (``api/deadline.py``) answers ``504
    #: TIMEOUT`` this many times: before the route runs (``deadline_times``), or after it did
    #: its work, a write stored (``deadline_after``: the deadline firing past the commit)
    deadline_times: dict[str, int] = field(default_factory=dict)
    deadline_after: dict[str, int] = field(default_factory=dict)
    #: the ``Retry-After`` (seconds) a 429, 503 or 504 carries
    retry_after: str = "0"
    #: whether model endpoints can be registered (the service's credential encryption is
    #: configured); without, ``PUT /v1/agents/model-key`` answers what the service does
    model_keys: bool = True
    #: how many registrations are answered as the replay of one the service has since
    #: dropped (its idempotent answer from before: nothing registered)
    stale_registrations: int = 0
    #: feedback by id, each stored once however often it is sent
    stored_feedback: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: uploaded documents by id, with the scope they were uploaded in
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: how an uploaded document ends (READY or FAILED), after how many reads answer STAGED
    document_outcome: str = "READY"
    document_reads_staged: int = 1
    calls: list[Call] = field(default_factory=list)
    #: what the requests and answers got wrong against the service's OpenAPI document
    violations: list[str] = field(default_factory=list)
    agent_tools: list[dict[str, Any]] = field(default_factory=lambda: list(AGENT_TOOLS))
    #: whether the catalog listing answers with an ETag (and honours If-None-Match)
    etags: bool = True
    _ids: itertools.count[int] = field(default_factory=itertools.count)
    #: the ``source_message_id``s already stored (the service's own message identity)
    _stored: set[str] = field(default_factory=set)
    #: each thread's messages as stored, in order: what a window gives back
    threads: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    #: reads of each document so far
    _reads: dict[str, int] = field(default_factory=dict)
    #: the memories ``remember`` stored, by id, as the service lists them (a superseded or
    #: forgotten one stays, no longer CURRENT); each with the user it was stored for
    memories: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: each thread's messages, in order, as the service lists them
    threads: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    #: how an agent's ``memory_forget`` is refused whatever it names (a 403 whose ``reason`` is
    #: this; ``plain``: one with no details); ``None``: as the service decides
    forget_refusal: str | None = None
    #: how long each named call takes before it is answered (seconds), and the order calls
    #: began (``+name``) and were answered (``-name``) in: what overlapped
    slow: dict[str, float] = field(default_factory=dict)
    timeline: list[str] = field(default_factory=list)
    #: ``memory_search`` by time gives each message's time (``said_at``), not its day alone
    said_at_on_search: bool = False
    #: the tools users allowed always, by permission id, each with its tenant and user (the
    #: service's ``tool_permissions``): one per tenant, user, tool and assignee
    permissions: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        MADE.append(self)

    def client(self, *, max_retries: int = 0) -> MemoryClient:
        transport = httpx.MockTransport(self._served)
        return MemoryClient(
            URL,
            api_key="test",
            max_retries=max_retries,
            http_client=httpx.AsyncClient(base_url=URL, transport=transport),
        )

    def named(self, name: str) -> list[Call]:
        return [call for call in self.calls if call.name == name]

    def agent_tool_calls(self) -> list[Call]:
        """The memory tool calls the agents made: every ``call_agent_tool`` but the harness's own
        read of what the user's previous conversation ended with (``chats.previous``, on a
        conversation's first message), known by its arguments. That read must be exactly the
        harness's, at most once a conversation: any other call is an agent's, and counts."""
        agents: list[Call] = []
        own: list[Call] = []
        for call in self.named("call_agent_tool"):
            harness = call.body["args"].get("query") == chats.LAST_SAID
            (own if harness else agents).append(call)
        assert all(
            c.path["name"] == "memory_search" and c.body["args"] == HARNESS_READ for c in own
        ), own
        conversations = [c.scope["thread_id"] for c in own]
        assert len(conversations) == len(set(conversations)), own
        return agents

    # ------------------------------------------------------------------ the API
    async def _served(self, request: httpx.Request) -> httpx.Response:
        """One request, taking what :attr:`slow` says its call takes, on :attr:`timeline`."""
        name = next(
            (n for m, p, n in ROUTES if m == request.method and re.fullmatch(p, request.url.path)),
            request.url.path,
        )
        self.timeline.append(f"+{name}")
        await asyncio.sleep(self.slow.get(name, 0))
        try:
            return self._checked(request)
        finally:
            self.timeline.append(f"-{name}")

    def _checked(self, request: httpx.Request) -> httpx.Response:
        response = self._handle(request)
        self.violations += CONTRACT.request(request) + CONTRACT.response(request, response)
        return response

    def _handle(self, request: httpx.Request) -> httpx.Response:
        for method, pattern, name in ROUTES:
            matched = re.fullmatch(pattern, request.url.path)
            if request.method == method and matched:
                json_body = request.headers.get("content-type", "").startswith("application/json")
                body = json.loads(request.content) if request.content and json_body else None
                if not json_body and request.content:
                    # a multipart upload carries its scope as a JSON form field
                    found = re.search(rb'name="scope"\r\n\r\n(\{.*?\})\r\n', request.content)
                    body = {"scope": json.loads(found.group(1))} if found else None
                call = Call(
                    name=name,
                    scope=_scope(request, body),
                    body=body,
                    idempotency_key=request.headers.get("idempotency-key"),
                    path=matched.groupdict(),
                    query=request.url.params,
                )
                refused = self._refusal(name, request) or _unbounded(body, request)
                if refused is not None:
                    return refused
                self.calls.append(call)
                answer = getattr(self, f"_{name}")(call)
                if self._spent(self.deadline_after, name):  # done, then past its deadline
                    answer = self._past_deadline(request)
                if isinstance(answer, httpx.Response):  # the call refused, as the service does
                    return answer
                status, answer = (
                    answer if isinstance(answer, tuple) else (CREATED.get(name, 200), answer)
                )
                if name == "catalog" and self.etags:
                    return _conditional(request, answer)
                if answer is None:
                    return httpx.Response(status)
                return httpx.Response(status, json=answer)
        return problem(404, request.url.path)

    @staticmethod
    def _spent(counts: dict[str, int], name: str) -> bool:
        """Whether one of ``name``'s counted failures is due now (and counts it)."""
        if counts.get(name, 0) <= 0:
            return False
        counts[name] -= 1
        return True

    def _past_deadline(self, request: httpx.Request) -> httpx.Response:
        """The deadline middleware's answer: its route class's budget in its detail."""
        read = request.method == "GET" or request.url.path in READ_POSTS
        kind, budget = ("read", 5) if read else ("write", 15)
        detail = f"The request exceeded its {budget} s {kind} deadline"
        return problem(504, request.url.path, detail=detail, retry_after=self.retry_after)

    def _refusal(self, name: str, request: httpx.Request) -> httpx.Response | None:
        """How the call fails, when a test said it does (``None``: it is answered)."""
        if self._spent(self.deadline_times, name):
            return self._past_deadline(request)
        if name in self.fail or self.fail_times.get(name, 0) > 0:
            if name in self.fail_times:
                self.fail_times[name] -= 1
            return problem(503, request.url.path, retry_after=self.retry_after)
        failure = self.failures.get(name)
        if failure == "timeout":
            raise httpx.ReadTimeout(f"{name} timed out", request=request)
        if failure == "malformed":
            return httpx.Response(200, content=b"<html>proxy error</html>")
        if isinstance(failure, int):
            return problem(failure, request.url.path, retry_after=self.retry_after)
        if name == "model_key" and not self.model_keys:
            return problem(
                503,
                request.url.path,
                detail="Agent credential encryption is not configured",
                retry_after=self.retry_after,
            )
        return None

    def _key(self, call: Call) -> dict[str, Any]:
        return {
            "key_id": "key_1",
            "tenant_id": self.tenant,
            "principal": "svc:harness",
            "role": self.role,
            "may_act_as": ["*"],
        }

    def _context(self, call: Call) -> dict[str, Any]:
        rendered = self.context_text
        requested = call.body.get("tools") or {}
        available = requested.get("available")
        answer: dict[str, Any] = {
            "rendered": rendered,
            "bundle_id": f"bnd_{next(self._ids)}",
            "token_estimate": 0,
            "evidence_status": self.evidence_status,
        }
        if self.missing_sections:
            answer["missing_sections"] = list(self.missing_sections)
        if self.shown:
            answer["memory_ids"] = list(self.shown)
        if available is not None and self.learned_skills:
            # the service offers what the agent learned to any agent with tools
            rendered += "\n\n## Learned skills for this task\n" + self.learned_skills
            answer["rendered"] = rendered
        if (
            available is not None
            and requested.get("hints", True)
            and len(available) >= HINTS_MIN_TOOLS
        ):
            chosen = self._candidates("", available)
            top = self.top_confidence
            said = [
                (i, n)
                for i, n in enumerate(chosen)
                if self.said_tools is None or n in self.said_tools
            ]
            if said or self.said_tools is None:
                rendered += "\n\n## Tools\n" + "\n".join(
                    f"- {n} (confidence {top - i / 10:.2f})" for i, n in said
                )
            if not self.omit_candidates:
                answer["tools"] = [
                    {"name": n, "confidence": round(max(0.0, top - i / 10), 2)}
                    for i, n in enumerate(chosen)
                ]
            answer["rendered"] = rendered
        answer["token_estimate"] = len(rendered) // 4
        if call.body.get("window", True) and call.body.get("window_format") == "messages":
            window = self._window(call.scope.get("thread_id"))
            if window:
                answer["conversation"] = {"thread_id": call.scope["thread_id"], "messages": window}
        elif call.body.get("window", True):
            # the window rendered in the text, as the service renders the recent conversation
            said = [
                f"{m['role']}: {m['text']}"
                for m in self._window(call.scope.get("thread_id"))
                if m["text"] and m["role"] in ("USER", "ASSISTANT")
            ]
            if said:
                answer["rendered"] += "\n\n## Recent conversation\n" + "\n".join(said)
        return answer

    def _window(self, thread: str | None) -> list[dict[str, Any]]:
        """The thread's replayable messages - the chat and the results of its tool calls -
        oldest first, as the service gives them back."""
        out = []
        for m in self.threads.get(thread or "", []):
            if m.get("kind", "VISIBLE") != "VISIBLE" and "tool_call_id" not in m:
                continue
            message = {"id": m["message_id"], "role": m["role"], "text": m["content"]}
            for key in ("tool_calls", "tool_call_id"):
                if key in m:
                    message[key] = m[key]
            if recorded := (m.get("custom_metadata") or {}).get("run_record"):
                message["run_record"] = recorded  # the caller's run record of it
            out.append(message)
        return out

    def _forget_refused(self, call: Call, args: dict[str, Any]) -> httpx.Response | None:
        """An agent's ``memory_forget`` of what the user said, refused as the service refuses
        it (``users_own_statement``, naming the memory), or as a test said."""
        path = "/v1/agent-tools/memory_forget"
        if self.forget_refusal is not None:
            reason = self.forget_refusal
            return problem(403, path, details=None if reason == "plain" else {"reason": reason})
        kept = self.memories.get(str(args.get("id")))
        if (
            kept is None
            or not call.scope.get("agent_id")
            or kept["user"] != call.scope.get("user_id")
        ):
            return None
        details = {"reason": "users_own_statement", "memory_id": args["id"]}
        detail = f"memory {args['id']} is the user's own statement: an agent cannot forget it"
        return problem(403, path, detail=detail, details=details)

    def _agent_tools(self, call: Call) -> dict[str, Any]:
        return {"tools": self.agent_tools}

    def _call_agent_tool(self, call: Call) -> dict[str, Any] | httpx.Response:
        """What each tool returns (the service's ``AgentTools`` handlers): search items with
        ids, a write's id, a profile block, ``tool_search``'s hints."""
        name, args = call.path["name"], call.body.get("args") or {}
        if name == "memory_forget" and (refused := self._forget_refused(call, args)) is not None:
            return refused
        results: dict[str, Any] = {
            "memory_search": [
                {
                    "id": "mem_1",
                    "kind": "memory",
                    "text": f"{name} found: the user prefers email",
                    "observed_on": "2026-09-01",
                },
                {
                    "id": "chk_1",
                    "kind": "chunk",
                    "text": "Returns: 30 days.",
                    "document_id": "doc_1",
                },
            ],
            "memory_remember": {"id": self._id("mem"), "deduplicated": False},
            "memory_update": {"id": self._id("mem"), "supersedes": args.get("id")},
            "memory_forget": {"id": args.get("id"), "forgotten": True},
            "profile_edit": {"block": args.get("block"), "text": args.get("new"), "version": 2},
        }
        if name == "tool_search":
            return {
                "result": self._hints(str(args.get("task", "")), call.body.get("toolbox") or [])
            }
        if name == "memory_search" and args.get("order") in ("newest", "oldest"):
            return {"result": self._by_time(call.scope, args)}
        return {"result": results[name]}

    def _by_time(self, scope: dict[str, Any], args: dict[str, Any]) -> list[dict[str, Any]]:
        """``memory_search`` by when things were said (the service's ``_by_time``): the visible
        messages of this conversation (``here``) or of every conversation of the scope's user,
        of one speaker (``said_by``), the newest or the oldest first, at most ``k`` (10)."""
        roles = {"user": "USER", "assistant": "ASSISTANT"}
        said = [
            m
            for thread, kept in self.threads.items()
            if not args.get("here") or thread == scope.get("thread_id")
            for m in kept
            if m.get("user_id") == scope.get("user_id")
            and m["kind"] == "VISIBLE"
            and m["role"] == roles.get(args.get("said_by") or "", m["role"])
        ]
        said.sort(key=lambda m: int(m["message_id"].removeprefix("msg_")))
        if args.get("order") == "newest":
            said.reverse()
        return [
            {
                "id": m["message_id"],
                "kind": "message",
                "text": f"{m['role']}: {m['content']}",
                "observed_on": m["occurred_at"][:10],
                "thread_id": m["thread_id"],
            }
            | ({"said_at": m["occurred_at"]} if self.said_at_on_search else {})
            for m in said[: int(args.get("k") or 10)]
        ]

    def _candidates(self, task: str, available: list[str]) -> list[str]:
        names = self.candidates_for.get(
            task, self.candidates if self.candidates is not None else available[:1]
        )
        return [n for n in names if n in available][:8]

    def _tool_hints(self, call: Call) -> dict[str, Any]:
        return self._hints(call.body["task"], call.body.get("available") or [])

    def _hints(self, task: str, available: list[str]) -> dict[str, Any]:
        """The service's hints view: each fitting tool with its confidence, success rate,
        argument values found and what is still missing; the learned plan."""
        chosen = self._candidates(task, available)
        tools = [
            {
                "name": n,
                "confidence": round(0.9 - i / 10, 2),
                "success_rate": 0.8,
                "args": {"sku": "SKU-1"},
                "missing": [{"arg": "qty", "question": "How many?"}],
            }
            | ({"next": True} if i == 0 else {})
            for i, n in enumerate(chosen)
        ]
        hints: dict[str, Any] = {"tools": tools}
        if chosen:
            plan = {"id": "proc_1", "name": task or "the task", "steps": chosen}
            hints["plan"] = plan | {"success_rate": 0.75, "runs": 4}
        return hints

    def _record_tool(self, call: Call) -> dict[str, Any]:
        args = json.dumps(call.body.get("args") or {}, sort_keys=True).encode()
        return {
            "invocation_id": self._id("inv"),
            "step": call.body.get("step") or 0,
            "args_hash": hashlib.sha256(args).hexdigest()[:16],
            "recorded": True,
        }

    def _feedback(self, call: Call) -> tuple[int, dict[str, Any]]:
        """As the service does: the record, ``201`` when stored, ``200`` with the stored one
        when its id was stored before; a vote waits for review."""
        body, scope = call.body, call.scope
        feedback_id = body.get("feedback_id") or self._id("fb")
        if feedback_id in self.stored_feedback:
            return 200, self.stored_feedback[feedback_id]
        record: dict[str, Any] = {
            **self._record(call, feedback_id),
            "agent_run_id": body.get("agent_run_id") or scope.get("agent_run_id"),
            "target_kind": body["target_kind"],
            "target_id": body["target_id"],
            "verdict": body["verdict"],
            "correction": body.get("correction"),
            "score": body.get("score"),
            "comment": body.get("comment"),
            "reviewer": body.get("reviewer"),
            "source": body.get("source") or "human",
            "evidence_refs": body.get("evidence_refs") or [],
            "metadata": body.get("metadata") or {},
        }
        if _waits_for_review(call):
            record["review"] = {"state": "pending"}
        self.stored_feedback[feedback_id] = record
        return 201, record

    def _record(self, call: Call, feedback_id: str) -> dict[str, Any]:
        """A stored feedback record's identity, as the service takes it from the call."""
        scope = call.scope
        return {
            "feedback_id": feedback_id,
            "tenant_id": scope.get("tenant_id") or self.tenant or "default",
            "workspace_id": scope.get("workspace_id"),
            "user_id": scope.get("user_id"),
            "agent_id": scope.get("agent_id"),
            "agent_run_id": scope.get("agent_run_id"),
            "trace_id": None,
            "correction": None,
            "score": None,
            "comment": None,
            "evidence_refs": [],
            "metadata": {},
            "created_at": datetime.now(UTC).isoformat(),
        }

    def _add_document(self, call: Call) -> dict[str, Any]:
        document_id = self._id("doc")
        self.documents[document_id] = call.scope
        return {
            "document_id": document_id,
            "filename": "upload",
            "checksum": "0" * 64,
            "size_bytes": 1,
            "job_ids": [self._id("job")],
        }

    def _document(self, call: Call) -> dict[str, Any] | httpx.Response:
        """A document's life: STAGED (its parse job queued or running) for the first reads,
        then READY — or FAILED, with the parse error. Read as the service does
        (``IngestionService.get_document``): ``404`` for one it does not hold, ``403`` for one
        the caller may not read (here: another user's, uploaded with no wider visibility)."""
        document_id = call.path["document_id"]
        uploaded = self.documents.get(document_id)
        path = f"/v1/documents/{document_id}"
        if uploaded is None:
            return problem(404, path, detail="Document not found")
        owner = uploaded.get("user_id")
        if owner and call.scope.get("user_id") not in (None, owner):
            return problem(403, path, detail="Access denied")
        reads = self._reads[document_id] = self._reads.get(document_id, 0) + 1
        staged = reads <= self.document_reads_staged
        status = "STAGED" if staged else self.document_outcome
        return {
            "document_id": document_id,
            "tenant_id": self.tenant or "default",
            "title": "upload",
            "filename": "upload",
            "media_type": "text/plain",
            "size_bytes": 1,
            "checksum": "0" * 64,
            "status": status,
            "archive_status": "STAGED" if staged else "ARCHIVED",
            "created_at": "2026-10-01T00:00:00Z",
            "last_error": "the file could not be parsed" if status == "FAILED" else None,
        }

    def _verify(self, call: Call) -> dict[str, Any]:
        """The service's grounding check: one verdict per claim, and — with claims, evidence
        and a run — the judge's verdict on the run, citing the memories the supported claims
        rest on (its ``judge_run``)."""
        claims = [
            {
                "claim": f"claim {i}",
                "verdict": "supported" if i >= self.unsupported else "unsupported",
                "evidence_ids": self.cited if i >= self.unsupported else [],
            }
            for i in range(self.claims)
        ]
        run_id = call.body.get("run_id") or call.scope.get("agent_run_id")
        feedback_id = None
        if self.claims and self.evidence and run_id:
            feedback_id = f"fb_judge_{run_id}_{call.body['bundle_id']}"
            self.stored_feedback[feedback_id] = {
                **self._record(call, feedback_id),
                "target_kind": "run",
                "target_id": run_id,
                "verdict": "confirm" if not self.unsupported else "reject",
                "reviewer": "judge:grounding",
                "source": "judge",
                "evidence_refs": [
                    {"source_type": "memory", "source_id": i}
                    for i in dict.fromkeys(self.cited)
                    if i.startswith("mem_")
                ],
            }
        return {
            "claims": claims,
            "supported": self.claims - self.unsupported,
            "unsupported": self.unsupported,
            "per_claim_hallucination_rate": (
                self.unsupported / self.claims if self.claims else 0.0
            ),
            "evidence_count": self.evidence,
            "feedback_id": feedback_id,
        }

    def _feedback_list(self, call: Call) -> dict[str, Any]:
        """The feedback on one target, newest first (one page)."""
        kind, target = call.query.get("target_kind"), call.query.get("target_id")
        found = [
            f
            for f in self.stored_feedback.values()
            if f["target_kind"] == kind and f["target_id"] == target
        ]
        return {"feedback": found[::-1], "next_cursor": None}

    def _messages(self, call: Call) -> dict[str, Any]:
        """One durable append. A message the service has already stored under its
        ``source_message_id`` is acknowledged as ``deduplicated``."""
        thread = call.scope.get("thread_id") or call.scope.get("agent_run_id") or "thr_1"
        acks = []
        kept = self.threads.setdefault(thread, [])
        for message in call.body["messages"]:
            n = next(self._ids)
            source_id = message.get("source_message_id") or f"anon_{n}"
            deduplicated = source_id in self._stored
            acks.append(
                {
                    "message_id": f"msg_{n}",
                    "thread_id": thread,
                    "session_id": "ses_1",
                    "turn_id": f"trn_{n}",
                    "sequence": len(kept) + 1,
                    "deduplicated": deduplicated,
                }
            )
            self._stored.add(source_id)
            if not deduplicated:
                kept.append(
                    {
                        "message_id": f"msg_{n}",
                        "thread_id": thread,
                        "session_id": "ses_1",
                        "turn_id": f"trn_{n}",
                        "role": message["role"],
                        "kind": message.get("kind") or "VISIBLE",
                        "sequence": len(kept) + 1,
                        "content": message["content"],
                        "author_principal": f"agent:{call.scope.get('agent_id') or 'a'}",
                        "user_id": call.scope.get("user_id"),
                        "agent_run_id": call.scope.get("agent_run_id"),
                        "occurred_at": NOW,
                        "archive_status": "STAGED",
                        "attachments": [],
                        "custom_metadata": message.get("custom_metadata") or {},
                    }
                    | {k: message[k] for k in ("tool_calls", "tool_call_id") if k in message}
                )
        return {"messages": acks}

    def _thread_messages(self, call: Call) -> dict[str, Any] | httpx.Response:
        """The thread's newest ``limit`` messages, oldest first (the INTERNAL ones only with
        ``include_internal``); ``404`` for a thread nothing was said in yet, as the service."""
        thread = call.path["thread_id"]
        if thread not in self.threads:
            return problem(404, f"/v1/threads/{thread}/messages", detail="Thread not found")
        internal = call.query.get("include_internal") == "true"
        limit = int(call.query.get("limit") or 50)
        found = [m for m in self.threads.get(thread, []) if internal or m["kind"] == "VISIBLE"]
        return {"thread_id": thread, "messages": found[-limit:]}

    def _message(self, call: Call) -> dict[str, Any] | httpx.Response:
        """One message by its id, under its thread's read rule as the service applies it: the
        thread's own user's agents only (``403``); ``404`` for one no thread holds (deleted)."""
        ident = call.path["message_id"]
        path = f"/v1/messages/{ident}"
        for kept in self.threads.values():
            for message in kept:
                if message["message_id"] == ident:
                    if message.get("user_id") != call.scope.get("user_id"):
                        return problem(403, path, detail="Not allowed to read this thread")
                    return {k: v for k, v in message.items() if k != "user_id"}
        return problem(404, path, detail="Message not found")

    # ------------------------------------------------------------------ memories
    def _remember(self, call: Call) -> tuple[int, dict[str, Any]]:
        """As the service does: the same content in the same scope is the memory already
        stored (``200``, ``deduplicated``)."""
        body, user = call.body, call.scope.get("user_id")
        for memory_id, kept in self.memories.items():
            if kept["content"] == body["content"] and kept["user"] == user and kept["current"]:
                return 200, {"memory_id": memory_id, "deduplicated": True}
        memory_id = self._id("mem")
        self.memories[memory_id] = {
            "content": body["content"],
            "user": user,
            "visibility": body.get("visibility") or "USER",
            "memory_type": body.get("memory_type") or "SEMANTIC",
            "current": True,
            "superseded_by": None,
            "supersedes": None,
            "created_at": NOW,
        }
        return 201, {"memory_id": memory_id, "deduplicated": False, "job_ids": []}

    def _memory_response(self, memory_id: str) -> dict[str, Any]:
        kept = self.memories[memory_id]
        status = "CURRENT" if kept["current"] else "SUPERSEDED"
        return {
            "memory_id": memory_id,
            "content": kept["content"],
            "memory_type": kept["memory_type"],
            "lifetime": "LONG_TERM",
            "visibility": kept["visibility"],
            "scope_level": "USER",
            "owner_principal": f"user:{kept['user']}",
            "temporal_status": status,
            "observed_at": kept["created_at"],
            "confidence": 0.9,
            "importance": 0.5,
            "reinforcement_count": 1,
            "evidence": [],
            "supersedes": kept["supersedes"],
            "superseded_by": kept["superseded_by"],
            "created_at": kept["created_at"],
            "updated_at": kept["created_at"],
        }

    def _visible(self, call: Call) -> list[str]:
        """The current memories of the caller's user, newest first."""
        user = call.scope.get("user_id")
        found = [i for i, m in self.memories.items() if m["current"] and m["user"] == user]
        return list(reversed(found))

    def _list_memories(self, call: Call) -> dict[str, Any]:
        """One page of the inventory, newest first, with the cursor of the next."""
        found = self._visible(call)
        limit = int(call.query.get("limit") or 100)
        start = int(call.query.get("cursor") or 0)
        page = found[start : start + limit]
        more = start + limit < len(found)
        return {
            "memories": [self._memory_response(i) for i in page],
            "next_cursor": str(start + limit) if more else None,
        }

    def _forget(self, call: Call) -> None:
        kept = self.memories.get(call.path["memory_id"])
        if kept is not None and kept["user"] != call.scope.get("user_id"):
            return problem(403, call.path["memory_id"])  # type: ignore[return-value]
        if kept is not None:
            kept["current"] = False

    def _supersede(self, call: Call) -> dict[str, Any]:
        old = call.path["memory_id"]
        kept = self.memories[old]
        new = self._id("mem")
        self.memories[new] = {
            **kept,
            "content": call.body["content"],
            "supersedes": old,
            "superseded_by": None,
        }
        kept["current"], kept["superseded_by"] = False, new
        return {"memory_id": new, "supersedes": old}

    def _recall(self, call: Call) -> dict[str, Any]:
        """The current memories sharing a word with the query, the most words first."""
        words = set(re.findall(r"\w+", call.body["query"].lower()))
        scored = [
            (len(words & set(re.findall(r"\w+", self.memories[i]["content"].lower()))), i)
            for i in self._visible(call)
        ]
        ranked = [i for score, i in sorted(scored, key=lambda s: -s[0]) if score]
        limit = int(call.body.get("limit") or 20)
        return {
            "items": [
                {"id": i, "kind": "memory", "text": self.memories[i]["content"]}
                for i in ranked[:limit]
            ]
        }

    def _catalog(self, call: Call) -> dict[str, Any]:
        names = call.query.get_list("names")
        return {"tools": [_catalog_tool(n, self.catalog[n]) for n in names if n in self.catalog]}

    def _suggestions(self, call: Call) -> dict[str, Any]:
        """The suggestions learned from the asking agent's decisions only, as the service
        answers them (its ``ctx.agent_id``: a scope with no agent reads none)."""
        agent = call.scope.get("agent_id") or ""
        return {"suggestions": [s for s in self.suggestions if (s.get("agent_id") or "") == agent]}

    def _accept(self, call: Call) -> Any:
        """Accepted by the agent it was learned from only (another's: 404, as the service)."""
        found = next(s for s in self.suggestions if s["id"] == call.path["suggestion_id"])
        if (found.get("agent_id") or "") != (call.scope.get("agent_id") or ""):
            path = f"/v1/tools/approval-suggestions/{found['id']}/accept"
            return problem(404, path, detail="no such approval suggestion")
        found["accepted"] = True
        tool = self.catalog.setdefault(found["tool"], {})
        tool["approve_when"] = found["rule"]
        return _catalog_tool(found["tool"], tool)

    def _put_catalog(self, call: Call) -> dict[str, Any]:
        return {"tools": [_catalog_tool(t["name"], t) for t in call.body["tools"]]}

    def _model_key(self, call: Call) -> dict[str, Any]:
        """The status the service answers: the endpoint as it keeps it, never its key."""
        if self.stale_registrations:
            self.stale_registrations -= 1
            return {
                "registered": False,
                "revoked": False,
                "revision": 0,
                "endpoint": None,
                "source": "service",
                "reason": "no endpoint registered for this agent",
            }
        endpoint = dict(call.body["endpoint"])
        endpoint["has_api_key"] = endpoint.pop("api_key", None) is not None
        return {
            "registered": True,
            "revoked": False,
            "revision": 1,
            "endpoint": endpoint,
            "source": "agent",
            "reason": "the agent's registered endpoint",
        }

    def _permissions(self, call: Call) -> dict[str, Any]:
        """The user's permissions in the key's tenant, oldest first, as the service lists
        them (without the tenant)."""
        user = call.query["user"]
        mine = [
            p for p in self.permissions.values() if (p["tenant"], p["user"]) == (self.tenant, user)
        ]
        return {"permissions": [_permission(p) for p in mine]}

    def _allow_tool(self, call: Call) -> dict[str, Any]:
        """Stored once per tenant, user, tool and assignee; allowing again answers the stored
        one."""
        body = call.body
        key = (self.tenant, body["user"], body["tool"], body.get("assignee"))
        for found in self.permissions.values():
            if (found["tenant"], found["user"], found["tool"], found["assignee"]) == key:
                return _permission(found)
        permission_id = self._id("tpm")
        self.permissions[permission_id] = {
            "permission_id": permission_id,
            "tenant": self.tenant,
            "user": body["user"],
            "tool": body["tool"],
            "assignee": body.get("assignee"),
            "allowed_by": body.get("allowed_by") or body["user"],
            "created_at": NOW,
        }
        return _permission(self.permissions[permission_id])

    def _id(self, prefix: str) -> str:
        return f"{prefix}_{next(self._ids)}"


def _permission(stored: dict[str, Any]) -> dict[str, Any]:
    """A permission as the service answers it."""
    return {k: v for k, v in stored.items() if k != "tenant"}


def _catalog_tool(name: str, fields: dict[str, Any]) -> dict[str, Any]:
    """A catalog entry as the service answers it: every member, the tier derived as the
    service derives it (``side_effects`` when set, else a hint that names one, else none)."""
    annotations = fields.get("annotations") or {}
    destructive = annotations.get("destructiveHint")
    derived = (
        "read"
        if annotations.get("readOnlyHint")
        else None
        if destructive is None
        else "irreversible"
        if destructive
        else "write"
    )
    entry: dict[str, Any] = {
        "tool_id": f"tool_{name}",
        "name": name,
        "version": 1,
        "description": "",
        "input_schema": {"type": "object"},
        "required": [],
        "argument_entity_types": {},
        "side_effects": None,
        "source": "manual",
        "server": None,
        "examples": [],
        "annotations": {},
        "approve_when": None,
        "schema_hash": "0" * 16,
        "workspace_id": None,
    }
    entry.update({k: v for k, v in fields.items() if k in entry or k in ("risk", "indexed")})
    entry.setdefault("risk", entry["side_effects"] or derived)
    return entry


def _waits_for_review(call: Call) -> bool:
    """The service's rule (its ADR 0028): a vote waits for the tenant administrator; a run's
    own status citing nothing, a decision on a tool call and an owner's edit of a memory
    do not."""
    body = call.body
    if body.get("target_kind") == "tool_call":
        return False
    if body.get("target_kind") == "memory" and body.get("verdict") not in ("confirm", "approve"):
        return False
    own_run = body.get("target_id") == (body.get("agent_run_id") or call.scope.get("agent_run_id"))
    return not (body.get("source") == "system" and own_run and not body.get("evidence_refs"))


#: The POSTs the service's deadline counts as reads (its ``api/deadline.py``).
READ_POSTS: Final = frozenset({"/v1/context", "/v1/recall", "/v1/tools/hints"})

#: The service's problem codes by status (its ``api/errors.py``), and whether a retry may pass.
PROBLEMS: Final[dict[int, tuple[str, bool]]] = {
    401: ("AUTHENTICATION", False),
    403: ("SCOPE_DENIED", False),
    404: ("NOT_FOUND", False),
    409: ("CONFLICT", False),
    413: ("VALIDATION", False),
    422: ("VALIDATION", False),
    429: ("RATE_LIMIT", True),
    503: ("DEPENDENCY_UNAVAILABLE", True),
    504: ("TIMEOUT", True),
}


def problem(
    status: int,
    instance: str,
    *,
    detail: str | None = None,
    retry_after: str = "0",
    details: dict[str, Any] | None = None,
) -> httpx.Response:
    """An RFC 9457 problem document as the memory service writes it."""
    code, retryable = PROBLEMS.get(status, ("INTERNAL", False))
    body: dict[str, Any] = {
        "type": f"urn:trellis:problem:{code.lower().replace('_', '-')}",
        "title": code.replace("_", " ").capitalize(),
        "status": status,
        "detail": detail or f"{code.lower()} (the fake memory service)",
        "instance": instance,
        "code": code,
        "retryable": retryable,
        "request_id": "req_fake",
    }
    if status == 422:
        body["details"] = {"errors": [{"loc": ["body"], "msg": "invalid"}]}
    if details is not None:
        body["details"] = details
    headers = {"content-type": "application/problem+json"}
    if retryable and status in (429, 503, 504):
        headers["retry-after"] = retry_after
    return httpx.Response(status, content=json.dumps(body).encode(), headers=headers)


#: The service's bounds on a caller's metadata object (its ``api/validation.py``), which its
#: OpenAPI document says only in words: keys, nesting (a flat object is 1) and serialised bytes.
METADATA_MAX_KEYS: Final = 32
METADATA_MAX_DEPTH: Final = 2
METADATA_MAX_BYTES: Final = 8 * 1024
#: Feedback's ``metadata.args`` (the decided call's arguments) is bounded as a recorded call's
#: arguments are: by serialised bytes, at any depth; its other keys as above, ``args`` counted
#: among the keys.
TOOL_JSON_MAX_BYTES: Final = 64 * 1024


def _size(value: Any) -> int:
    return len(json.dumps(value, separators=(",", ":"), default=str).encode())


def _depth(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + max((_depth(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((_depth(v) for v in value), default=0)
    return 0


def _unbounded(body: Any, request: httpx.Request) -> httpx.Response | None:
    """``422`` for a body whose ``metadata`` or ``custom_metadata`` the service would refuse."""
    for key in ("metadata", "custom_metadata"):
        value = body.get(key) if isinstance(body, dict) else None
        if not isinstance(value, dict):
            continue
        rest = value
        if key == "metadata" and "args" in value:  # only feedback's body has ``metadata``
            rest = {k: v for k, v in value.items() if k != "args"}
            if _size(value["args"]) > TOOL_JSON_MAX_BYTES:
                return problem(422, request.url.path, detail="metadata.args out of the bounds")
        if (
            len(value) > METADATA_MAX_KEYS
            or _depth(rest) > METADATA_MAX_DEPTH
            or _size(rest) > METADATA_MAX_BYTES
        ):
            return problem(422, request.url.path, detail=f"{key} out of the service's bounds")
    return None


def _conditional(request: httpx.Request, answer: Any) -> httpx.Response:
    """A listing with a strong ETag of its content: ``304`` when the client already has it."""
    digest = hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest()[:16]
    etag = f'"{digest}"'
    if request.headers.get("if-none-match") == etag:
        return httpx.Response(304, headers={"etag": etag})
    return httpx.Response(200, json=answer, headers={"etag": etag})


def _scope(request: httpx.Request, body: Any) -> dict[str, Any]:
    """The scope a request carries: in its body, else in its headers and query."""
    if isinstance(body, dict) and isinstance(body.get("scope"), dict):
        return body["scope"]
    scope: dict[str, Any] = {
        k: v for k, v in request.url.params.items() if k not in ("names", "user")
    }
    for header, name in (("x-trellis-tenant", "tenant_id"), ("x-trellis-user", "user_id")):
        if header in request.headers:
            scope[name] = request.headers[header]
    return scope
