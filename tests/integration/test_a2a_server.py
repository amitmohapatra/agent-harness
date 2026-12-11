"""The A2A server against the real a2a-sdk client, over ``httpx.ASGITransport``: the card, a
run streamed to completion, a pause answered by the next message, cancellation and signed push
notifications. Calling a remote agent is ``test_a2a_remote``."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
import pytest
from a2a.client import A2ACardResolver, Client, ClientCallContext, ClientConfig, ClientFactory
from a2a.extensions.common import HTTP_EXTENSION_HEADER
from a2a.helpers import new_data_part, new_message, new_text_part
from a2a.types import (
    CancelTaskRequest,
    GetTaskRequest,
    Role,
    SendMessageRequest,
    StreamResponse,
    Task,
    TaskPushNotificationConfig,
    TaskState,
    TaskStatus,
)
from a2a.utils.errors import A2AError
from fastapi import FastAPI
from google.protobuf.json_format import MessageToDict

from tests.support.arm import arm
from trellis import Harness, Settings
from trellis.contracts import RunStatus
from trellis.harness.a2a.identity import EXTENSION_URI
from trellis.harness.a2a.push import PushNotifier
from trellis.harness.agent import Agent
from trellis.harness.identity import IDENTITY_HEADER, identity_headers
from trellis.harness.outbound import TargetRefused, validate_url
from trellis.harness.runtime import Runtime
from trellis.runs.webhooks import SIGNATURE_HEADER, verify_signature

URL = "http://a2a.test/agents/greeter"
TENANT = "default"


async def greeter(input: Any, agent: Runtime) -> Any:
    """Greets, and asks where to deploy when asked to ask."""
    if input == "whoami":
        return {"user": agent.user, "thread": agent.thread, "run": agent.run_id}
    if input == "boom":
        raise RuntimeError("boom")
    if input == "hold":
        await asyncio.sleep(60)  # until a newer message takes over
    if isinstance(input, str) and input.startswith("ask"):
        region = await agent.ask("Which region?", expects={"type": "string"})
        return f"deploying to {region}"
    return f"hello {input}"


def serve() -> tuple[FastAPI, Harness, Agent]:
    harness = Harness(config=Settings())
    agent = harness.wrap(greeter, id="greeter")
    app = FastAPI()
    agent.serve_a2a(app, URL)
    return app, harness, agent


def asgi(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a2a.test")


async def connect(http: httpx.AsyncClient) -> Client:
    card = await A2ACardResolver(http, URL).get_agent_card()
    return ClientFactory(ClientConfig(httpx_client=http)).create(card)


def caller(user: str = "u1") -> ClientCallContext:
    headers = {HTTP_EXTENSION_HEADER: EXTENSION_URI, **identity_headers(TENANT, user)}
    return ClientCallContext(service_parameters=headers)


async def send(
    client: Client,
    text: str = "",
    *,
    task_id: str = "",
    context_id: str | None = None,
    data: dict[str, Any] | None = None,
    user: str = "u1",
    metadata: dict[str, Any] | None = None,
) -> list[StreamResponse]:
    parts = [new_text_part(text)] if text else []
    if data is not None:
        parts.append(new_data_part(data))
    message = new_message(parts, context_id=context_id, role=Role.ROLE_USER)
    if task_id:
        message.task_id = task_id
    if metadata:
        message.metadata.update(metadata)
    request = SendMessageRequest(message=message)
    return [r async for r in client.send_message(request, context=caller(user))]


def states(responses: Sequence[StreamResponse]) -> list[Any]:
    found = []
    for response in responses:
        which = response.WhichOneof("payload")
        if which == "task":
            found.append(response.task.status.state)
        elif which == "status_update":
            found.append(response.status_update.status.state)
    return found


def task_id_of(responses: Sequence[StreamResponse]) -> str:
    for response in responses:
        if response.WhichOneof("payload") == "task":
            return response.task.id
        if response.WhichOneof("payload") == "status_update":
            return response.status_update.task_id
    raise AssertionError("no task in the stream")


def artifacts(responses: Sequence[StreamResponse]) -> list[Any]:
    found: list[Any] = []
    for response in responses:
        if response.WhichOneof("payload") == "artifact_update":
            for part in response.artifact_update.artifact.parts:
                which = part.WhichOneof("content")
                found.append(part.text if which == "text" else MessageToDict(part.data))
    return found


def status_texts(responses: Sequence[StreamResponse]) -> list[str]:
    return [
        p.text
        for r in responses
        if r.WhichOneof("payload") == "status_update"
        for p in r.status_update.status.message.parts
        if p.WhichOneof("content") == "text"
    ]


@pytest.fixture
async def served() -> AsyncIterator[tuple[Client, Harness]]:
    app, harness, _ = serve()
    async with asgi(app) as http:
        yield await connect(http), harness
    await harness.aclose()


# --------------------------------------------------------------------------- serving


async def test_the_card_describes_the_agent_where_the_url_says() -> None:
    app, harness, _ = serve()
    async with asgi(app) as http:
        response = await http.get("/agents/greeter/.well-known/agent-card.json")
    card = response.json()
    assert card["name"] == "greeter"
    assert card["description"] == "Greets, and asks where to deploy when asked to ask."
    assert card["supportedInterfaces"][0]["url"] == URL
    assert card["capabilities"]["streaming"] and card["capabilities"]["pushNotifications"]
    assert card["capabilities"]["extensions"][0]["uri"] == EXTENSION_URI
    await harness.aclose()


async def test_the_card_says_what_h_wrap_was_told_the_agent_does() -> None:
    """``h.wrap(description=)`` "says what it does (its A2A card ...; else its function's
    docstring)": the card ignored it and showed the docstring (or "the <id> agent")."""
    harness = Harness(config=Settings())
    agent = harness.wrap(greeter, id="greeter", description="Books tables for the team.")
    app = FastAPI()
    agent.serve_a2a(app, URL)
    async with asgi(app) as http:
        card = (await http.get("/agents/greeter/.well-known/agent-card.json")).json()
    assert card["description"] == "Books tables for the team."
    await harness.aclose()


async def test_a_run_streams_to_completion_and_the_task_is_the_run(
    served: tuple[Client, Harness],
) -> None:
    client, harness = served
    responses = await send(client, "world")
    assert states(responses)[0] == TaskState.TASK_STATE_SUBMITTED
    assert TaskState.TASK_STATE_WORKING in states(responses)
    assert states(responses)[-1] == TaskState.TASK_STATE_COMPLETED
    assert artifacts(responses) == ["hello world"]
    record = await harness.runs.get(task_id_of(responses))
    assert record is not None and record.status is RunStatus.SUCCESS and record.user_id == "u1"


async def test_a_blank_message_is_a_rejected_task_and_no_run(
    served: tuple[Client, Harness],
) -> None:
    client, harness = served
    responses = await send(client, "  \n ")
    assert states(responses)[-1] == TaskState.TASK_STATE_REJECTED
    assert any("blank" in t for t in status_texts(responses))
    assert await harness.runs.get(task_id_of(responses)) is None


async def test_identity_comes_from_the_header_and_the_thread_is_the_context(
    served: tuple[Client, Harness],
) -> None:
    client, _ = served
    responses = await send(client, "whoami", user="u7")
    seen = artifacts(responses)[0]
    assert seen["user"] == "u7" and seen["run"] == task_id_of(responses)
    assert seen["thread"] == responses[0].task.context_id


async def test_a_call_without_the_trusted_header_is_401_unless_identity_is_given() -> None:
    """The rule ``serve_chat`` keeps: nobody is anonymous; the card stays public."""
    app, harness, _ = serve()
    send_message = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {}}
    async with asgi(app) as http:
        card = await http.get("/agents/greeter/.well-known/agent-card.json")
        assert card.status_code == 200
        missing = await http.post("/agents/greeter", json=send_message)
        assert missing.status_code == 401
        assert missing.headers["content-type"] == "application/problem+json"
        assert f"no {IDENTITY_HEADER} header" in missing.json()["detail"]
        elsewhere = identity_headers("another-tenant", "u1")
        refused = await http.post("/agents/greeter", json=send_message, headers=elsewhere)
        assert refused.status_code == 401 and "not served here" in refused.json()["detail"]
        trusted = await http.post(
            "/agents/greeter", json=send_message, headers=identity_headers(TENANT, "u1")
        )
        assert trusted.status_code == 200  # past the gate: the SDK answers (a JSON-RPC error)
    await harness.aclose()
    overridden = FastAPI()
    other = Harness(config=Settings())
    other.wrap(greeter, id="greeter").serve_a2a(overridden, URL, identity=lambda context: "u9")
    async with asgi(overridden) as http:
        answered = await http.post("/agents/greeter", json=send_message)
        assert answered.status_code == 200  # the deployment names its callers itself
    await other.aclose()


async def test_a_message_with_mode_interrupt_takes_over_its_contexts_working_run(
    served: tuple[Client, Harness],
) -> None:
    client, _ = served
    held = asyncio.create_task(send(client, "hold", context_id="c-busy"))
    await asyncio.sleep(0.2)  # the first run works
    newer = await send(client, "again", context_id="c-busy", metadata={"mode": "interrupt"})
    assert artifacts(newer) == ["hello again"]
    assert states(await asyncio.wait_for(held, 10))[-1] == TaskState.TASK_STATE_CANCELED
    with pytest.raises(A2AError, match=r"metadata\.mode"):
        await send(client, "x", context_id="c-busy", metadata={"mode": "now"})


async def test_a_failing_run_fails_the_task(served: tuple[Client, Harness]) -> None:
    client, _ = served
    responses = await send(client, "boom")
    assert states(responses)[-1] == TaskState.TASK_STATE_FAILED
    assert "boom" in " ".join(status_texts(responses))


async def test_a_pause_is_input_required_and_the_next_message_resumes_it(
    served: tuple[Client, Harness],
) -> None:
    client, harness = served
    paused = await send(client, "ask me")
    assert states(paused)[-1] == TaskState.TASK_STATE_INPUT_REQUIRED
    assert "Which region?" in status_texts(paused)
    task_id = task_id_of(paused)

    with pytest.raises(A2AError):  # another user's task does not exist for them
        await send(client, "eu", task_id=task_id, user="mallory")
    record = await harness.runs.get(task_id)
    assert record is not None and record.status is RunStatus.PAUSED

    resumed = await send(client, "eu", task_id=task_id)
    assert states(resumed)[-1] == TaskState.TASK_STATE_COMPLETED
    assert artifacts(resumed) == ["deploying to eu"]
    record = await harness.runs.get(task_id)
    assert record is not None and record.status is RunStatus.SUCCESS and record.attempt == 2


async def test_another_replica_rebuilds_a_paused_task_from_the_run_store() -> None:
    app, harness, agent = serve()
    replica = FastAPI()
    agent.serve_a2a(replica, URL)  # same runs, a server that never saw the task
    async with asgi(app) as http:
        paused = await send(await connect(http), "ask me")
    task_id, context_id = task_id_of(paused), paused[0].task.context_id
    async with asgi(replica) as http:
        client = await connect(http)
        task = await client.get_task(GetTaskRequest(id=task_id), context=caller())
        assert task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
        assert task.status.message.parts[0].text == "Which region?"
        resumed = await send(client, "eu", task_id=task_id, context_id=context_id)
    assert artifacts(resumed) == ["deploying to eu"]
    await harness.aclose()


async def test_a_paused_task_can_be_cancelled(served: tuple[Client, Harness]) -> None:
    client, harness = served
    task_id = task_id_of(await send(client, "ask me"))
    cancelled = await client.cancel_task(CancelTaskRequest(id=task_id), context=caller())
    assert cancelled.status.state == TaskState.TASK_STATE_CANCELED
    record = await harness.runs.get(task_id)
    assert record is not None and record.status is RunStatus.CANCELLED


async def test_a_push_url_that_is_not_public_https_is_refused_at_registration(
    served: tuple[Client, Harness],
) -> None:
    client, _ = served
    task_id = task_id_of(await send(client, "ask me"))
    with pytest.raises(A2AError):
        await client.create_task_push_notification_config(
            TaskPushNotificationConfig(task_id=task_id, url="http://localhost/hook", token="t"),
            context=caller(),
        )


# --------------------------------------------------------------------------- push


def test_push_targets_are_public_https_only() -> None:
    assert validate_url("https://93.184.216.34/hook") == "https://93.184.216.34/hook"
    for refused in (
        "http://93.184.216.34/hook",
        "https://localhost/hook",
        "https://10.0.0.1/hook",
        "https://user:pw@example.com/",
        "https://service.internal/",
        "https://printer.local/",
        "https://app.localhost/",  # docs/surfaces.md: never a .local/.internal/.localhost name
    ):
        with pytest.raises(TargetRefused):
            validate_url(refused)


async def test_a_push_is_signed_with_the_registered_token() -> None:
    seen: list[httpx.Request] = []

    def receive(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    from a2a.server.context import ServerCallContext
    from a2a.server.tasks import InMemoryPushNotificationConfigStore

    configs = InMemoryPushNotificationConfigStore()
    await configs.set_info(
        "run-1",
        TaskPushNotificationConfig(task_id="run-1", url="https://93.184.216.34/hook", token="tok"),
        ServerCallContext(),
    )
    notifier = PushNotifier(
        configs, client=httpx.AsyncClient(transport=httpx.MockTransport(receive))
    )
    task = Task(
        id="run-1", context_id="c1", status=TaskStatus(state=TaskState.TASK_STATE_COMPLETED)
    )
    await notifier.send_notification("run-1", task)
    assert len(seen) == 1
    request = seen[0]
    assert verify_signature("tok", request.headers[SIGNATURE_HEADER], request.content)
    assert request.headers["X-A2A-Notification-Token"] == "tok"
    assert not await notifier.deliver("https://93.184.216.34/hook", "", "run-1", b"{}")
    assert not await notifier.validate_url("https://localhost/hook")


# --------------------------------------------------------------------------- answers


def test_an_answer_is_read_as_the_decision_it_names() -> None:
    from trellis.contracts import Interrupt, InterruptDecision, InterruptReason, ToolCall
    from trellis.harness.a2a.executor import _decision
    from trellis.harness.governance.decision import CHOICES, CONVERSATION

    def message(text: str = "", data: dict[str, Any] | None = None) -> Any:
        parts = [new_text_part(text)] if text else []
        if data is not None:
            parts.append(new_data_part(data))
        return new_message(parts, role=Role.ROLE_USER)

    call = ToolCall(tool="pay", args={}, task="t")
    approval = Interrupt(
        tenant_id="t",
        run_id="r",
        reason=InterruptReason.APPROVAL,
        question="Approve pay?",
        tool_call=call,
        options=list(CHOICES),
    )
    question = Interrupt(tenant_id="t", run_id="r", question="Where?")
    assert _decision(approval, message("yes")) == (InterruptDecision.APPROVE, "yes")
    assert _decision(approval, message("deny"))[0] is InterruptDecision.REJECT
    words = {
        InterruptDecision.APPROVE: ("approve", "approved", "yes", "ok", " Allow "),
        InterruptDecision.REJECT: ("reject", "rejected", "no", "deny", "DENIED"),
        InterruptDecision.CANCEL: ("cancel", "abort", "stop"),
    }
    for decided, said in words.items():  # each word the surface documents, in any case
        assert [_decision(approval, message(w))[0] for w in said] == [decided] * len(said)
    edited = {"decision": "edit", "amount": 7, "comment": "less", "remember": "run"}
    assert _decision(approval, message(data=edited)) == (InterruptDecision.EDIT, {"amount": 7})
    assert _decision(approval, message(data={"amount": 5})) == (
        InterruptDecision.EDIT,
        {"amount": 5},
    )
    assert _decision(question, message("cancel"))[0] is InterruptDecision.CANCEL
    assert _decision(question, message("eu")) == (InterruptDecision.ANSWER, "eu")
    assert (
        _decision(question, message(data={"decision": "approve"}))[0] is InterruptDecision.APPROVE
    )
    with pytest.raises(ValueError, match="approval"):
        _decision(approval, message("maybe"))
    # plain chat: one of the choices it was told, by its words or its value
    picked = (InterruptDecision.ANSWER, CONVERSATION.value)
    assert _decision(approval, message("Allow for this conversation.")) == picked
    assert _decision(approval, message(data={"answer": "run"})) == picked


async def test_the_a2a_routes_are_in_the_openapi_document_and_still_served_by_the_sdk() -> None:
    from fastapi import HTTPException
    from starlette.applications import Starlette

    from trellis.harness.a2a.server import served_by_the_sdk

    harness = Harness(config=Settings())
    app = FastAPI()
    agent = harness.wrap(greeter, id="greeter")
    agent.serve_a2a(app, URL)
    harness.wrap(greeter, id="other").serve_a2a(app, "http://a2a.test/agents/other")  # one tag
    doc = app.openapi()
    assert [t["name"] for t in doc["tags"]] == ["a2a"]
    rpc = doc["paths"]["/agents/greeter"]["post"]
    methods = rpc["requestBody"]["content"]["application/json"]["schema"]["properties"]["method"]
    assert {"SendMessage", "SendStreamingMessage", "CancelTask"} <= set(methods["enum"])
    assert set(rpc["responses"]["200"]["content"]) == {"application/json", "text/event-stream"}
    assert "get" in doc["paths"]["/agents/greeter/.well-known/agent-card.json"]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://a2a.test") as http:
        card = await http.get("/agents/greeter/.well-known/agent-card.json")
        assert card.status_code == 200 and card.json()["name"] == "greeter"  # the SDK's route
        modes = ["text/plain", "application/json"]  # it takes and gives text and JSON
        assert card.json()["defaultInputModes"] == card.json()["defaultOutputModes"] == modes
    [tag] = doc["tags"]
    assert tag["description"].startswith("A2A surface (serve_a2a)")
    assert tag["externalDocs"]["url"].rstrip("/") == "https://a2a-protocol.org"
    request = rpc["requestBody"]["content"]["application/json"]["schema"]
    assert request["type"] == "object" and request["required"] == ["jsonrpc", "method"]
    with pytest.raises(HTTPException):
        await served_by_the_sdk()
    bare = Starlette()
    agent.serve_a2a(bare, URL)  # a plain Starlette app: served, nothing to document
    assert len(bare.router.routes) == 2


async def test_an_answer_carries_a_comment_and_an_approval_remembered_for_the_run() -> None:
    from trellis import tool

    @tool(side_effects="write")  # allowed for the conversation
    def deploy(region: str) -> str:
        """Deploy to a region."""
        return f"deployed to {region}"

    async def deployer(input: Any, agent: Runtime) -> Any:
        return [await agent.tools.call("deploy", region=r) for r in ("eu", "us")]

    harness = Harness(config=Settings())
    app = FastAPI()
    arm(harness.wrap(deployer, id="deployer"), [deploy]).serve_a2a(app, URL)
    async with asgi(app) as http:
        client = await connect(http)
        paused = await send(client, "deploy")
        assert states(paused)[-1] == TaskState.TASK_STATE_INPUT_REQUIRED
        asked = [
            MessageToDict(p.data)
            for r in paused
            if r.WhichOneof("payload") == "status_update"
            for p in r.status_update.status.message.parts
            if p.WhichOneof("content") == "data"
        ]
        assert asked[-1]["tool_call"]["tool"] == "deploy"  # the call under approval
        task_id = task_id_of(paused)
        done = await send(
            client,
            "approve",
            task_id=task_id,
            data={"comment": "both regions today", "remember": "run"},
        )
    assert artifacts(done) == [["deployed to eu", "deployed to us"]]  # asked once
    record = await harness.runs.get(task_id)
    assert record is not None and record.last_resolution is not None
    assert record.last_resolution.comment == "both regions today"
    assert record.last_resolution.remember == "run"
    await harness.aclose()


async def test_an_answer_that_allows_always_is_kept_as_always(
    memory_harness: Harness, memory_service: Any
) -> None:
    """A data part's ``"remember": "always"`` (Always allow, with a memory service) reaches the
    resolution as itself: the permission is kept for the user, and the next conversation does
    not ask."""
    from trellis import tool

    memory_service.tenant = TENANT  # the tenant the callers' identity names
    calls: list[str] = []

    @tool(side_effects="write")
    def deploy(region: str) -> str:
        """Deploy to a region."""
        calls.append(region)
        return f"deployed to {region}"

    async def deployer(input: Any, agent: Runtime) -> Any:
        return await agent.tools.call("deploy", region="eu")

    app = FastAPI()
    agent = arm(memory_harness.wrap(deployer, id="deployer"), [deploy])
    agent.serve_a2a(app, URL)
    async with asgi(app) as http:
        client = await connect(http)
        paused = await send(client, "deploy")
        assert states(paused)[-1] == TaskState.TASK_STATE_INPUT_REQUIRED
        task_id = task_id_of(paused)
        unknown = await send(client, "approve", task_id=task_id, data={"remember": "forever"})
        assert states(unknown)[-1] == TaskState.TASK_STATE_INPUT_REQUIRED and calls == []
        await send(client, "approve", task_id=task_id, data={"remember": "always"})
    record = await memory_harness.runs.get(task_id)
    assert record is not None and record.last_resolution is not None
    assert record.last_resolution.remember == "always"
    await memory_harness.writes.drain()
    assert [(p["tool"], p["assignee"]) for p in memory_service.permissions.values()] == [
        ("deploy", None)
    ]
    user = record.user_id
    assert user is not None
    again = await agent.run("deploy", user=user, thread="another-chat")  # not asked again
    assert again.status is RunStatus.SUCCESS and calls == ["eu", "eu"], again


async def test_a_run_a_schedule_fired_is_its_users_task_to_read_and_answer() -> None:
    """A run a schedule fired acts for the schedule's user (``on_behalf_of``; it has no
    ``user_id``), and over A2A it is their task as on the chat surface (``identity.run_user``):
    they read it and answer its question; another user's call finds no such task."""
    app, harness, agent = serve()
    schedule = await agent.schedule("0 8 * * *", user="u1", input="ask me", tenant=TENANT)
    run_id = (await harness.runs.schedules.fire(schedule.schedule_id)).run_id
    assert await harness.worker([agent]).run_once() is True
    record = await harness.runs.get(run_id)
    assert record is not None and record.status is RunStatus.PAUSED
    assert (record.user_id, record.on_behalf_of) == (None, "u1")
    async with asgi(app) as http:
        client = await connect(http)
        with pytest.raises(A2AError):
            await client.get_task(GetTaskRequest(id=run_id), context=caller("mallory"))
        task = await client.get_task(GetTaskRequest(id=run_id), context=caller())
        assert task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
        with pytest.raises(A2AError):
            await send(client, "eu", task_id=run_id, user="mallory")
        answered = await send(client, "eu", task_id=run_id, context_id=task.context_id)
    assert "this task is not yours to answer" not in status_texts(answered)
    record = await harness.runs.get(run_id)
    assert record is not None and record.status is not RunStatus.PAUSED, record
    await harness.aclose()
