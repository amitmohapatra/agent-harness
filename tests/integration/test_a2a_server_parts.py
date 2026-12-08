"""The A2A server piece by piece: who is calling, where a push may go and how it is signed,
the task store, run events as task updates, and the executor's refusals and endings."""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from a2a.client import Client
from a2a.helpers import new_data_part, new_message, new_text_part
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.types import (
    CancelTaskRequest,
    ListTasksRequest,
    Part,
    Role,
    SendMessageRequest,
    Task,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from a2a.utils.errors import InvalidRequestError
from fastapi import FastAPI

from tests.integration.test_a2a_server import (
    URL,
    asgi,
    caller,
    connect,
    send,
    states,
    status_texts,
    task_id_of,
)
from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.planned import Call
from trellis import Harness, Runtime, Settings, tool
from trellis.contracts import (
    AgentError,
    AgentExecutionContext,
    RunEvent,
    RunEventType,
    RunOutcome,
    RunRecord,
    RunStart,
    RunStatus,
)
from trellis.harness.a2a import executor as executor_module
from trellis.harness.a2a import push
from trellis.harness.a2a import tasks as tasks_module
from trellis.harness.a2a.executor import RunExecutor
from trellis.harness.a2a.identity import HeaderIdentity, header
from trellis.harness.a2a.push import PushNotifier
from trellis.harness.a2a.server import agent_card
from trellis.harness.a2a.tasks import RunTaskStore, task_from_run
from trellis.harness.a2a.translate import (
    Update,
    text_and_data,
    update_for,
    value_part,
    values,
)
from trellis.harness.agent import Agent
from trellis.harness.identity import IDENTITY_HEADER, IdentityRefused, identity_headers
from trellis.harness.outbound import TargetRefused, checked, validate_url
from trellis.harness.runs import LocalRuns
from trellis.runs.webhooks import verify_signature

TENANT = "default"


async def tenant() -> str:
    """The tenant a task store reads runs in (a harness's ``tenant``)."""
    return TENANT


def call_context(user: str | None = "u1", raw: str | None = None) -> ServerCallContext:
    if raw is not None:
        return ServerCallContext(state={"headers": {IDENTITY_HEADER: raw}})
    headers = identity_headers(TENANT, user) if user is not None else {}
    return ServerCallContext(state={"headers": headers})


# --------------------------------------------------------------------------- identity


async def test_the_identity_header_names_the_user_of_the_keys_tenant() -> None:
    harness = Harness(config=Settings())
    resolve = HeaderIdentity(harness)
    with pytest.raises(IdentityRefused, match="not served here"):
        resolve(call_context("u1"))  # the key not asked yet: no tenant is served
    await harness._key_info()
    assert resolve(call_context("u1")) == "u1"
    # nobody is anonymous: no header is refused, as on the chat surface
    with pytest.raises(IdentityRefused, match=f"no {IDENTITY_HEADER} header"):
        resolve(call_context(None))
    await harness.aclose()


def test_an_identity_header_of_4096_characters_is_read() -> None:
    from trellis.harness.identity import trusted_user

    raw = '{"user_id": "' + "u" * (4096 - len('{"user_id": ""}')) + '"}'
    assert len(raw) == 4096
    assert trusted_user(raw, "acme") == "u" * (4096 - 15)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("x" * 4097, "too long"),
        ("{not json", "not JSON"),
        ('["a list"]', "must be a JSON object"),
        ('{"tenant_id": "other", "user_id": "u"}', "tenant 'other' is not served here"),
        ('{"tenant_id": "default"}', "names no user"),
    ],
    ids=["too-long", "not-json", "not-an-object", "another-tenant", "no-user"],
)
async def test_an_identity_header_it_cannot_act_on_is_refused(raw: str, reason: str) -> None:
    harness = Harness(config=Settings())
    await harness._key_info()
    with pytest.raises(IdentityRefused, match=reason):
        HeaderIdentity(harness)(call_context(raw=raw))
    await harness.aclose()


def test_a_caller_whose_identity_is_refused_owns_no_task() -> None:
    # the SDK's owner scope (task listing, push configs) of a refused caller is nobody's: the
    # serving route refuses such a call first, and a resolver of the deployment's may refuse too
    def refusing(context: ServerCallContext) -> str:
        raise IdentityRefused("no such caller")

    assert tasks_module.owner(refusing)(call_context()) == tasks_module.REFUSED_OWNER
    assert tasks_module.owner(lambda context: "u1")(call_context()) == "u1"


def test_a_context_without_headers_has_no_identity_header() -> None:
    assert header(ServerCallContext(state={}), IDENTITY_HEADER) == ""
    assert header(ServerCallContext(state={"headers": "garbage"}), IDENTITY_HEADER) == ""
    assert header(ServerCallContext(state={"headers": {"other": "x"}}), IDENTITY_HEADER) == ""


# --------------------------------------------------------------------------- the card


async def test_the_card_describes_what_the_target_says_about_itself() -> None:
    class Described:
        description = "  Finds spare parts.  "

        async def __call__(self, input: Any, agent: Runtime) -> Any:
            return input

    class Silent:
        async def __call__(self, input: Any, agent: Runtime) -> Any:
            return input

    harness = Harness(config=Settings())
    assert agent_card(harness.wrap(Described(), id="parts"), URL).description == (
        "Finds spare parts."
    )
    assert agent_card(harness.wrap(Silent(), id="quiet"), URL).description == "the quiet agent"
    await harness.aclose()


# --------------------------------------------------------------------------- push


def test_a_push_url_is_normalised_and_checked_without_resolving_it() -> None:
    assert validate_url(" https://hooks.example.com ") == "https://hooks.example.com/"
    assert validate_url("https://Hooks.Example.com.:8443/h?x=1") == (
        "https://hooks.example.com:8443/h?x=1"  # the host, as it is named without the dot
    )
    assert validate_url("https://[::ffff:93.184.216.34]/h") == "https://[::ffff:93.184.216.34]/h"
    longest = "https://example.com/" + "a" * (2048 - len("https://example.com/"))
    assert validate_url(longest) == longest  # 2,048 characters: the most a url may have
    for refused, reason in (
        ("https://example.com/" + "a" * (2049 - len("https://example.com/")), "too long"),
        ("https://[::1]/hook", "private address"),
        ("https://[::ffff:10.0.0.1]/hook", "private address"),
        ("https://printer.local/", "local host"),
        ("https://example.com/#frag", "no credentials or fragment"),
        # SEC-R-9: a trailing dot names the same host, and a number is an address
        ("https://localhost./", "local host"),
        ("https://x.internal./", "local host"),
        ("https://2130706433/", "a number"),
        ("https://127.1/", "a number"),
        ("https://0x7f000001/", "a number"),
        ("https://example.com:port/", "port"),
    ):
        with pytest.raises(TargetRefused, match=reason):
            validate_url(refused)


@pytest.fixture
def resolving(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Name resolution answered from a table (a name missing from it does not resolve)."""
    table: dict[str, Any] = {}

    def getaddrinfo(host: str, *args: Any, **kwargs: Any) -> list[Any]:
        if host not in table:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 0)) for a in table[host]]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return table


async def test_every_address_a_push_host_resolves_to_must_be_public(
    resolving: dict[str, Any],
) -> None:
    resolving["public.example"] = ["93.184.216.34"]
    resolving["mixed.example"] = ["93.184.216.34", "10.0.0.7"]
    resolving["empty.example"] = []
    resolving["rebound.example"] = ["127.0.0.1"]
    assert await checked("https://public.example./hook") == "https://public.example/hook"
    with pytest.raises(TargetRefused, match="private address"):
        await checked("https://mixed.example/hook")
    with pytest.raises(TargetRefused, match="private address"):
        await checked("https://empty.example/hook")
    with pytest.raises(TargetRefused, match="private address"):
        await checked("https://rebound.example/hook")  # a public name for a local address
    with pytest.raises(TargetRefused, match="does not resolve"):
        await checked("https://nowhere.example/hook")
    with pytest.raises(TargetRefused, match="https"):
        await checked("http://public.example/hook")  # the lexical half, first
    notifier = PushNotifier(configs=None)  # type: ignore[arg-type]
    assert await notifier.validate_url("https://public.example/hook")
    assert not await notifier.validate_url("https://mixed.example/hook")


async def test_a_push_is_retried_until_it_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [httpx.Response(500), httpx.ConnectError("reset"), httpx.Response(202)]
    seen: list[httpx.Request] = []

    def receive(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    pauses: list[float] = []

    async def no_wait(seconds: float) -> None:
        pauses.append(seconds)

    monkeypatch.setattr(push.asyncio, "sleep", no_wait)
    notifier = PushNotifier(
        configs=None,  # type: ignore[arg-type]
        client=httpx.AsyncClient(transport=httpx.MockTransport(receive)),
    )
    assert await notifier.deliver("https://93.184.216.34/hook", "tok", "run-1", b"{}")
    assert len(seen) == 3 and pauses == [0.2, 0.4]
    assert all(verify_signature("tok", r.headers["X-Trellis-Signature"], b"{}") for r in seen)
    assert seen[0].headers["X-Trellis-Event"] == "a2a.task_update"


async def test_a_push_that_is_never_accepted_or_may_not_go_is_dropped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr(push.asyncio, "sleep", no_wait)
    attempts: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(300 if len(attempts) == 1 else 410)  # a redirect is not taken

    notifier = PushNotifier(
        configs=None,  # type: ignore[arg-type]
        client=httpx.AsyncClient(transport=httpx.MockTransport(refuse)),
    )
    with caplog.at_level(logging.WARNING, logger="trellis.a2a.push"):
        assert not await notifier.deliver("https://93.184.216.34/hook", "tok", "run-1", b"{}")
        assert not await notifier.deliver("https://10.1.1.1/hook", "tok", "run-2", b"{}")
    assert len(attempts) == 3
    assert "A2A push attempt 3 for run-1 failed: HTTP 410" in caplog.text
    assert "A2A push target refused for run-2" in caplog.text


# --------------------------------------------------------------------------- tasks


def record(status: RunStatus, **fields: Any) -> RunRecord:
    start = RunStart(
        run_id="run_1", tenant_id=TENANT, agent_id="greeter", user_id="u1", thread_id="th"
    )
    return RunRecord.from_start(start).model_copy(update={"status": status, **fields})


def test_a_failed_run_is_a_failed_task_with_its_error() -> None:
    task = task_from_run(
        record(RunStatus.ERROR, input="go", error=AgentError(code="Boom", message="it broke"))
    )
    assert task.status.state == TaskState.TASK_STATE_FAILED
    assert task.status.message.parts[0].text == "it broke"
    assert task.history[0].parts[0].text == "go"
    assert task.context_id == "th"


def test_a_tasks_state_follows_its_runs_as_documented() -> None:
    """docs/surfaces.md: QUEUED submitted, RUNNING working, PAUSED input-required, SUCCESS (and
    PARTIAL) completed, ERROR/TIMEOUT failed, CANCELLED canceled; a refused run rejected."""
    states = {
        RunStatus.QUEUED: TaskState.TASK_STATE_SUBMITTED,
        RunStatus.RUNNING: TaskState.TASK_STATE_WORKING,
        RunStatus.PAUSED: TaskState.TASK_STATE_INPUT_REQUIRED,
        RunStatus.SUCCESS: TaskState.TASK_STATE_COMPLETED,
        RunStatus.PARTIAL: TaskState.TASK_STATE_COMPLETED,
        RunStatus.ERROR: TaskState.TASK_STATE_FAILED,
        RunStatus.TIMEOUT: TaskState.TASK_STATE_FAILED,
        RunStatus.CANCELLED: TaskState.TASK_STATE_CANCELED,
        RunStatus.REJECTED: TaskState.TASK_STATE_REJECTED,
    }
    assert set(states) == set(RunStatus)
    for status, state in states.items():
        assert task_from_run(record(status)).status.state == state, status


def test_a_finished_run_carries_its_result_as_the_tasks_artifact() -> None:
    task = task_from_run(record(RunStatus.SUCCESS, output={"n": 1}))
    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    [artifact] = task.artifacts
    assert (artifact.artifact_id, artifact.name) == ("run_1-result", "result")
    assert values(artifact.parts) == [{"n": 1.0}]
    assert list(task.history) == []


async def test_the_task_store_lists_and_deletes_what_it_holds() -> None:
    runs = LocalRuns()
    store = RunTaskStore(runs, agent_id="greeter", user_of=lambda context: "u1", tenant=tenant)
    context = ServerCallContext()
    task = Task(id="t1", context_id="c1", status=TaskStatus(state=TaskState.TASK_STATE_WORKING))
    await store.save(task, context)
    listed = await store.list(ListTasksRequest(), context)
    assert [t.id for t in listed.tasks] == ["t1"]
    await store.delete("t1", context)
    assert await store.get("t1", context) is None


async def test_a_task_being_opened_or_of_another_agent_is_not_rebuilt() -> None:
    runs = LocalRuns()
    await runs.start(
        RunStart(run_id="run_x", tenant_id=TENANT, agent_id="other", user_id="u1", input="hi")
    )
    await runs.finish("run_x", RunStatus.SUCCESS, output="done")
    store = RunTaskStore(runs, agent_id="greeter", user_of=lambda context: "u1", tenant=tenant)
    assert await store.get("run_x", ServerCallContext()) is None  # another agent's run
    store.opening("run_y")
    assert await store.get("run_y", ServerCallContext()) is None


# --------------------------------------------------------------------------- translate


def event(kind: RunEventType, **fields: Any) -> RunEvent:
    context = AgentExecutionContext.create(tenant_id=TENANT, agent_id="a", agent_run_id="run_1")
    return RunEvent.of(context, kind, 0, **fields)


def test_text_and_progress_keep_the_task_working() -> None:
    text = update_for(
        event(RunEventType.TEXT_MESSAGE_CONTENT, message_id="m1", data={"delta": "hel"})
    )
    assert text is not None and text.parts[0].text == "hel"
    assert not text.terminal
    assert (
        update_for(event(RunEventType.TEXT_MESSAGE_CONTENT, message_id="m1", data={"delta": ""}))
        is None
    )
    assert update_for(event(RunEventType.TEXT_MESSAGE_START, message_id="m1")) is None
    progress = update_for(
        event(RunEventType.TOOL_CALL_START, tool_call_id="c1", data={"tool": "refund"})
    )
    assert progress is not None and progress.state == TaskState.TASK_STATE_WORKING
    assert values(progress.parts) == [
        {"event": "TOOL_CALL_START", "tool_call_id": "c1", "tool": "refund"}
    ]


def test_an_ending_without_an_error_says_how_it_ended() -> None:
    timeout = update_for(event(RunEventType.RUN_FINISHED, outcome=RunOutcome.TIMEOUT))
    assert timeout is not None and timeout.state == TaskState.TASK_STATE_FAILED
    assert timeout.parts[0].text == "the run ended timeout"


def test_every_ending_is_the_task_state_a2a_names() -> None:
    states = {
        RunOutcome.SUCCESS: TaskState.TASK_STATE_COMPLETED,
        RunOutcome.PARTIAL: TaskState.TASK_STATE_COMPLETED,  # an answer, cut short
        RunOutcome.INTERRUPT: TaskState.TASK_STATE_INPUT_REQUIRED,
        RunOutcome.ERROR: TaskState.TASK_STATE_FAILED,
        RunOutcome.TIMEOUT: TaskState.TASK_STATE_FAILED,
        RunOutcome.REJECTED: TaskState.TASK_STATE_REJECTED,
        RunOutcome.CANCELLED: TaskState.TASK_STATE_CANCELED,
    }
    assert set(states) == set(RunOutcome)
    asked = {"interrupt": {"question": "Which plan?"}}
    for outcome, state in states.items():
        data = asked if outcome is RunOutcome.INTERRUPT else {}
        update = update_for(event(RunEventType.RUN_FINISHED, outcome=outcome, data=data))
        assert update is not None and update.state == state, outcome
        # a task cannot leave a final state: all but a question are final
        assert update.terminal is (outcome is not RunOutcome.INTERRUPT), outcome
    partial = update_for(
        event(RunEventType.RUN_FINISHED, outcome=RunOutcome.PARTIAL, data={"result": "half"})
    )
    assert partial is not None and partial.result == "half"


def test_a_pause_says_what_a_caller_renders_and_nothing_else() -> None:
    told = {
        "interrupt_id": "i1",
        "reason": "approval",
        "ui": "choice",
        "options": ["a"],
        "multiple": True,
        "expects": {"type": "string"},
        "ui_schema": {"x": 1},
        "component": "Picker",
        "props": {"p": 1},
        "payload": {"amount": 5},
        "tool_call": {"tool": "pay"},
    }
    kept_back = {"question": "Pay?", "run_id": "run_1", "tenant_id": "t", "evidence": ["x"]}
    update = update_for(
        event(
            RunEventType.RUN_FINISHED,
            outcome=RunOutcome.INTERRUPT,
            data={"interrupt": {**told, **kept_back}},
        )
    )
    assert update is not None and update.parts[0].text == "Pay?"
    assert values(update.parts[1:]) == [told]  # the documented fields, all and only them


@pytest.mark.parametrize(
    "kind",
    [
        RunEventType.STEP_STARTED,
        RunEventType.STEP_FINISHED,
        RunEventType.TOOL_CALL_START,
        RunEventType.TOOL_CALL_ARGS,
        RunEventType.TOOL_CALL_END,
        RunEventType.TOOL_CALL_RESULT,
        RunEventType.CONTEXT_LOADED,
        RunEventType.CUSTOM,
    ],
)
def test_each_progress_event_keeps_the_task_working_and_says_itself(kind: RunEventType) -> None:
    update = update_for(event(kind, tool_call_id="c1", data={"n": 1}))
    assert update is not None and update.state == TaskState.TASK_STATE_WORKING
    assert values(update.parts) == [{"event": kind.value, "tool_call_id": "c1", "n": 1}]


def test_a_file_the_run_keeps_is_named_in_a_working_update_never_sent_or_linked() -> None:
    """A2A has no route that serves a run's file: its ``file`` event names it (what a client
    shows), with no bytes and no link — ``serve_chat`` serves it (docs/surfaces.md)."""
    kept = {"name": "file", "file": "chart.png", "size": 2048, "content_type": "image/png"}
    update = update_for(event(RunEventType.CUSTOM, data={**kept, "source": "execute"}))
    assert update is not None and update.state == TaskState.TASK_STATE_WORKING
    assert values(update.parts) == [{"event": "CUSTOM", **kept, "source": "execute"}]
    assert [p.WhichOneof("content") for p in update.parts] == ["data"]


def test_values_and_parts_convert_both_ways() -> None:
    assert value_part(object()).WhichOneof("content") == "text"  # not JSON: its text
    assert value_part({"a": 1}).WhichOneof("content") == "data"
    assert text_and_data(None) == ("", {})
    message = new_message(
        [
            new_text_part("first"),
            new_data_part([1, 2]),  # data that is no object merges nothing
            Part(url="https://files.example/report.pdf"),
            Part(raw=b"\x89PNG", media_type="image/png"),  # bytes carry no value here
            new_data_part({"answer": 42}),
            new_text_part("second"),
        ],
        role=Role.ROLE_USER,
    )
    assert text_and_data(message) == ("first\nsecond", {"answer": 42.0})
    assert values(message.parts) == [
        "first",
        [1.0, 2.0],
        "https://files.example/report.pdf",
        {"answer": 42.0},
        "second",
    ]


# --------------------------------------------------------------------------- the executor


class Queue:
    """An event queue that keeps what the executor enqueues."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    async def enqueue_event(self, event: Any) -> None:
        self.events.append(event)

    def states(self) -> list[Any]:
        return [e.status.state for e in self.events if isinstance(e, TaskStatusUpdateEvent)]

    def texts(self) -> list[str]:
        return [
            p.text
            for e in self.events
            if isinstance(e, TaskStatusUpdateEvent)
            for p in e.status.message.parts
        ]


async def waiter(input: Any, agent: Runtime) -> Any:
    if input == "ask":
        return await agent.ask("Which region?")
    if input == "ops":
        return await agent.ask("Which region?", assignee="role:ops")
    await asyncio.Event().wait()
    return "never"


@pytest.fixture
async def executor(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[RunExecutor, Agent]]:
    # nothing saves what the executor announces here (``Queue`` is not the SDK's): a new
    # task's run does not wait for it
    monkeypatch.setattr(tasks_module, "OPEN_SECONDS", 0)
    harness = Harness(config=Settings())
    await harness._key_info()  # what execute() asks first: the tenant the header is checked against
    agent = harness.wrap(waiter, id="waiter")
    resolve = HeaderIdentity(harness)
    tasks = RunTaskStore(harness.runs, agent_id="waiter", user_of=resolve, tenant=harness._tenant)
    yield RunExecutor(agent, resolve, tasks), agent
    await harness.aclose()


def request(
    task_id: str,
    *,
    state: Any = None,
    text: str = "hi",
    user: str | None = "u1",
    raw: str | None = None,
) -> RequestContext:
    message = new_message([new_text_part(text)], context_id="c1", role=Role.ROLE_USER)
    task = (
        Task(id=task_id, context_id="c1", status=TaskStatus(state=state))
        if state is not None
        else None
    )
    return RequestContext(
        call_context(user, raw),
        request=SendMessageRequest(message=message),
        task_id=task_id,
        context_id="c1",
        task=task,
    )


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        (TaskState.TASK_STATE_COMPLETED, "this task has ended"),
        (TaskState.TASK_STATE_WORKING, "still working"),
    ],
    ids=["ended", "working"],
)
async def test_a_message_to_a_task_that_cannot_take_one_is_refused(
    executor: tuple[RunExecutor, Agent], state: Any, reason: str
) -> None:
    run, _ = executor
    with pytest.raises(InvalidRequestError, match=reason):
        await run.execute(request("t1", state=state), Queue())  # type: ignore[arg-type]


async def test_a_new_task_never_takes_the_id_of_an_existing_run(
    executor: tuple[RunExecutor, Agent],
) -> None:
    run, agent = executor
    await agent.harness.runs.start(
        RunStart(run_id="run_taken", tenant_id=TENANT, agent_id="waiter", user_id="eve")
    )
    with pytest.raises(InvalidRequestError, match="no task run_taken"):
        await run.execute(request("run_taken"), Queue())  # type: ignore[arg-type]


async def test_a_caller_with_a_refused_identity_is_refused(
    executor: tuple[RunExecutor, Agent],
) -> None:
    run, _ = executor
    with pytest.raises(InvalidRequestError, match="not JSON"):
        await run.execute(request("t1", raw="{nope"), Queue())  # type: ignore[arg-type]
    with pytest.raises(InvalidRequestError, match="not JSON"):
        await run.cancel(request("t1", raw="{nope"), Queue())  # type: ignore[arg-type]


async def test_an_answer_to_someone_elses_question_keeps_the_task_waiting(
    executor: tuple[RunExecutor, Agent],
) -> None:
    run, agent = executor
    queue = Queue()
    await run.execute(request("run_q", text="ask"), queue)  # type: ignore[arg-type]
    assert queue.states()[-1] == TaskState.TASK_STATE_INPUT_REQUIRED
    again = Queue()
    await run.execute(
        request("run_q", state=TaskState.TASK_STATE_INPUT_REQUIRED, text="eu", user="mallory"),
        again,  # type: ignore[arg-type]
    )
    assert again.states() == [TaskState.TASK_STATE_INPUT_REQUIRED]
    assert again.texts() == ["this task is not yours to answer"]
    record = await agent.harness.runs.get("run_q")
    assert record is not None and record.status is RunStatus.PAUSED


async def test_a_question_assigned_to_someone_else_is_not_the_callers_to_answer(
    executor: tuple[RunExecutor, Agent],
) -> None:
    """A question the agent assigned to someone else (``role:ops``) is theirs, answered
    through the inbox: the task's own caller answering it keeps it waiting."""
    run, agent = executor
    await run.execute(request("run_ops", text="ops"), Queue())  # type: ignore[arg-type]
    again = Queue()
    await run.execute(
        request("run_ops", state=TaskState.TASK_STATE_INPUT_REQUIRED, text="eu"),
        again,  # type: ignore[arg-type]
    )
    assert again.texts() == ["this task is not yours to answer"]
    record = await agent.harness.runs.get("run_ops")
    assert record is not None and record.status is RunStatus.PAUSED


async def test_cancelling_a_task_no_run_holds_still_ends_it_once(
    executor: tuple[RunExecutor, Agent],
) -> None:
    run, _ = executor
    queue = Queue()
    await run.cancel(request("run_none"), queue)  # type: ignore[arg-type]
    await run.cancel(request("run_none"), queue)  # type: ignore[arg-type]
    assert queue.states() == [TaskState.TASK_STATE_CANCELED]  # the terminal state, sent once


async def test_a_stream_that_breaks_fails_the_task_once(
    executor: tuple[RunExecutor, Agent], caplog: pytest.LogCaptureFixture
) -> None:
    run, _ = executor

    async def broken() -> AsyncIterator[RunEvent]:
        yield event(RunEventType.RUN_STARTED)
        raise RuntimeError("the harness broke")

    queue = Queue()
    with caplog.at_level(logging.WARNING, logger="trellis.a2a"):
        await run._stream(queue, "t1", "c1", broken())  # type: ignore[arg-type]
    assert queue.states()[-1] == TaskState.TASK_STATE_FAILED
    assert queue.texts()[-1] == "the run ended without a result"
    assert "A2A task t1 failed: the harness broke" in caplog.text
    finished = Update(TaskState.TASK_STATE_COMPLETED, result="late")
    await run._apply(None, "t1", finished)  # type: ignore[arg-type]  # already settled: nothing


async def test_a_stream_cancelled_from_outside_stays_cancelled(
    executor: tuple[RunExecutor, Agent],
) -> None:
    run, _ = executor
    opened = asyncio.Event()

    async def endless() -> AsyncIterator[RunEvent]:
        yield event(RunEventType.RUN_STARTED)
        opened.set()
        await asyncio.Event().wait()

    queue = Queue()
    streaming = asyncio.create_task(run._stream(queue, "t1", "c1", endless()))  # type: ignore[arg-type]
    await opened.wait()
    streaming.cancel()  # the server going away, not cancel(): the task is not settled here
    with pytest.raises(asyncio.CancelledError):
        await streaming
    assert TaskState.TASK_STATE_CANCELED not in queue.states()
    assert run._settle("t1")


def test_settled_tasks_are_remembered_up_to_a_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor_module, "MAX_SETTLED", 1)
    run = RunExecutor(None, lambda c: "u", None)  # type: ignore[arg-type]
    assert run._settle("a") and not run._settle("a")
    assert run._settle("b")
    assert run._settle("a")  # forgotten once the bound pushed it out


# --------------------------------------------------------------------------- over the wire


WORKING = asyncio.Event()


async def slow_greeter(input: Any, agent: Runtime) -> Any:
    if input == "wait":
        WORKING.set()
        await asyncio.Event().wait()
    if input == "ask":
        return f"deploying to {await agent.ask('Which region?')}"
    return f"hello {input}"


@pytest.fixture
async def wire() -> AsyncIterator[tuple[Client, Harness]]:
    harness = Harness(config=Settings())
    app = FastAPI()
    harness.wrap(slow_greeter, id="greeter").serve_a2a(app, URL)
    async with asgi(app) as http:
        yield await connect(http), harness
    await harness.aclose()


async def test_a_working_task_can_be_cancelled(wire: tuple[Client, Harness]) -> None:
    client, harness = wire
    assert isinstance(harness.runs, LocalRuns)
    WORKING.clear()
    # the in-process transport answers once the stream ends: the send runs in the background
    sent = asyncio.create_task(send(client, "wait"))
    await WORKING.wait()  # the task is saved before its run starts: a cancel finds it now
    [task_id] = list(harness.runs._runs)
    cancelled = await client.cancel_task(CancelTaskRequest(id=task_id), context=caller())
    assert cancelled.status.state == TaskState.TASK_STATE_CANCELED
    assert states(await sent)[-1] == TaskState.TASK_STATE_CANCELED
    record = await harness.runs.get(task_id)
    assert record is not None and record.status is RunStatus.CANCELLED


@pytest.mark.parametrize("framework", list(BUILDERS))
async def test_tasks_cancel_stops_a_working_run_on_every_adapter(
    framework: str, tmp_path: Path
) -> None:
    """``tasks/cancel`` of a task whose run is in a tool call stops the run — CANCELLED with
    the reason, the call cut short — as ``agent.cancel`` does."""
    started, finished = asyncio.Event(), []

    @tool(side_effects="read")
    async def wait(seconds: int) -> str:
        """Wait a while."""
        started.set()
        await asyncio.sleep(seconds)
        finished.append(seconds)
        return "waited"

    harness = Harness(config=Settings())
    plan: list[Call] = [("wait", {"seconds": 30})]
    target, tools = await BUILDERS[framework](harness, [wait], tmp_path, plan)
    app = FastAPI()
    arm(harness.wrap(target, id="greeter"), tools).serve_a2a(app, URL)
    async with asgi(app) as http:
        client = await connect(http)
        sent = asyncio.create_task(send(client, "wait"))
        await asyncio.wait_for(started.wait(), 20)
        assert isinstance(harness.runs, LocalRuns)
        [task_id] = list(harness.runs._runs)
        cancelled = await client.cancel_task(CancelTaskRequest(id=task_id), context=caller())
        assert cancelled.status.state == TaskState.TASK_STATE_CANCELED
        assert states(await sent)[-1] == TaskState.TASK_STATE_CANCELED
    record = await harness.runs.get(task_id)
    assert record is not None and record.status is RunStatus.CANCELLED, record
    assert finished == []  # stopped while it waited
    await harness.aclose()


async def test_a_cancel_word_answers_a_question_by_ending_the_run(
    wire: tuple[Client, Harness],
) -> None:
    client, harness = wire
    task_id = task_id_of(await send(client, "ask"))
    ended = await send(client, "cancel", task_id=task_id)
    assert states(ended)[-1] == TaskState.TASK_STATE_CANCELED
    record = await harness.runs.get(task_id)
    assert record is not None and record.status is RunStatus.CANCELLED


async def test_an_unreadable_decision_asks_again(wire: tuple[Client, Harness]) -> None:
    client, _ = wire
    task_id = task_id_of(await send(client, "ask"))
    again = await send(client, task_id=task_id, data={"decision": "perhaps"})
    assert states(again)[-1] == TaskState.TASK_STATE_INPUT_REQUIRED
    assert "Which region?" in status_texts(again)
    done = await send(client, "eu", task_id=task_id)
    assert states(done)[-1] == TaskState.TASK_STATE_COMPLETED


async def test_a_task_is_rejected_once(executor: tuple[RunExecutor, Agent]) -> None:
    run, _ = executor
    queue = Queue()
    await run._rejected(queue, "t1", "c1", "the message is blank")  # type: ignore[arg-type]
    await run._rejected(queue, "t1", "c1", "again")  # type: ignore[arg-type]  # settled: nothing
    assert queue.states() == [TaskState.TASK_STATE_REJECTED]
    assert queue.texts() == ["the message is blank"]
