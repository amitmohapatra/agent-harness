"""An investigation, kept as tests: "start a slow task in the background, keep chatting in the
same chat, get the result later" through ``ReAct`` with Deep Agents' own async sub-agents (an
``AsyncSubAgent`` dict, ``{"name", "description", "graph_id", "url"}``, in ``subagents=``), one
user, one thread.

The remote sub-agent is a stand-in Agent Protocol server (FastAPI on a local port, below): the
five routes the ``langgraph_sdk`` client calls from ``deepagents.middleware.async_subagents``
— a thread made, a run started on it, the run read, the thread read, the run cancelled — whose
run works until the test ends it (``StandIn.release``: the order of events, never the clock)
and then answers :data:`RESULT`. No model is called: the chat model is scripted, and reads a
task id as a model would, from what it is shown.

Each test asserts what a user needs; a test whose docstring starts "Today:" pins an observation
that is not what a user needs, as the evidence of a finding. What they show:

* T1 and T2: the task starts, the turn ends at once with the task id, the next message is
  answered while the task runs. The five tools say what they do by default (:data:`RISKS`):
  a status check or the list never asks a person, a start, an update or a cancel is announced.
* T3: Deep Agents keeps its task list in the graph's state (``async_tasks``) and a ``ReAct``
  graph's state is its run's, so the harness carries that list from a conversation's turn to
  its next one (``adapters.langgraph.CARRIED``): ``check``, ``list``, ``update`` and
  ``cancel`` find the task in a later turn, memory on or off, and another user's thread of
  the same name does not. It is kept in the process that ran the turn and in the file store
  (``harness.files``): a turn another server runs, or one after a restart, starts with it;
  two turns that overlap (one waiting for an approval, a worker's still running) each keep
  their tasks.
* H: each task is a child run of the turn that started it (``bridges.async_tasks``), held
  while it runs and ended — ``SUCCESS``, ``ERROR``, ``CANCELLED`` — when a later check, list
  or cancel says how the task ended; a cancelled turn cancels the tasks it started, on their
  server and as runs (the next turn's list has them, cancelled).
* Nothing tells the chat when the task ends; with no ``url`` it cannot start; memory on, the
  start's result in a later turn's history is left as it was said, and a status check's is
  marked out of date.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, Final, cast

import httpx
import pytest
import uvicorn
from deepagents import create_deep_agent
from fastapi import FastAPI, HTTPException, Request
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import tool as lc_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langgraph_sdk._async.runs import RunsClient

from tests.contract.test_runs_wire import RunsService
from tests.support.arm import arm, declaring
from tests.support.chat_model import ScriptedChatModel, own_words
from tests.support.journals import journal_of
from tests.support.openapi import runs_contract
from trellis import Harness, ReAct, Runtime, Settings, middleware, tool
from trellis.contracts import ConfigurationError, RunEventType, RunOutcome, RunRecord, RunStatus
from trellis.harness import background, conversation, pipeline, snapshots
from trellis.harness.adapters.langgraph import LangGraphAdapter, bound_tools, notified
from trellis.harness.agent import Agent
from trellis.harness.agui import threads as threads_module
from trellis.harness.agui.sse import decode
from trellis.harness.agui.threads import Threads
from trellis.harness.bridges import async_tasks
from trellis.harness.bridges.helpers import HELPER
from trellis.harness.budget import LIMIT
from trellis.harness.harness import LOCAL_TENANT
from trellis.harness.identity import conversation_key
from trellis.harness.runs import LocalRuns
from trellis.harness.tools.base import max_age
from trellis.runs import Job

#: What the background task answers on the server.
RESULT: Final = "OPTIMUM: x=42, cost=7"

USER: Final = "ada"
THREAD: Final = "chat-1"
TOOLS: Final = (
    "start_async_task",
    "check_async_task",
    "update_async_task",
    "cancel_async_task",
    "list_async_tasks",
)
#: What the five tools do, as the harness declares them (``task_tools.TOOLS``).
RISKS: Final = {
    "start_async_task": "write",
    "update_async_task": "write",
    "cancel_async_task": "write",
    "check_async_task": "read",
    "list_async_tasks": "read",
}
START: Final = (
    "start_async_task",
    {"description": "Find the optimum.", "subagent_type": "optimizer"},
)
#: Everything a start sends the server (``client.runs.create``): the graph, the task's text, the
#: SDK's stream defaults and (Deep Agents 0.7.30 on) the config naming the run that started it
#: (``deepagents_parent``) — no idempotency key, no metadata.
SENT: Final = {
    "assistant_id",
    "input",
    "stream_mode",
    "stream_resumable",
    "stream_subgraphs",
    "config",
}
#: What Deep Agents' ``list_async_tasks`` says of a thread with no task.
NO_TASKS: Final = "No async subagent tasks tracked."


def asked_to_do(server: StandIn) -> list[tuple[str, str]]:
    """What the server was asked to do — a thread made, a run started or cancelled (its POSTs)
    — leaving out the reads of a task's run and thread with which Deep Agents (0.7.27 on)
    pulls a task's status itself, before each model call and after a final answer."""
    return [call for call in server.calls if call[0] == "POST"]


def only_read(server: StandIn, since: int = 0) -> bool:
    """Whether every call the server got from ``since`` on reads a task (a status pull)."""
    return all(method == "GET" for method, _ in server.calls[since:])


# --------------------------------------------------------------------------- the stand-in server
class StandIn:
    """An Agent Protocol server standing for a remote sub-agent's: exactly the routes the
    ``langgraph_sdk`` client calls from Deep Agents' async sub-agent tools. A run is ``running``
    until the test ends it (:meth:`release`) and then ``success``, its thread's last message
    :data:`RESULT` — whatever the clock says: a turn that ends while its task works did not
    wait for it, and a task that ends within a turn does so at a step the test chose, proved
    by the order things happen in, not by how long they took (a loaded machine's turn can
    take seconds)."""

    def __init__(self) -> None:
        #: every task runs until :meth:`release` (and again from :meth:`hold`)
        self.held = True
        #: released, a task ends only once this says so too, and stays ended (``None``: at
        #: once) — what a test's order of events says it waits for
        self.ends_after: Callable[[], bool] | None = None
        #: why every task fails once it ends (``None``: it succeeds)
        self.fails: str | None = None
        #: the server refuses to cancel a run
        self.refuses_cancel = False
        self.runs: dict[str, dict[str, Any]] = {}  # by thread id (the task id): its latest run
        self.calls: list[tuple[str, str]] = []  # (method, path), in order
        self.headers: list[dict[str, str]] = []
        self.bodies: list[Any] = []
        self.app = FastAPI()
        self.url = ""
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        app = self.app

        @app.post("/threads")  # client.threads.create()
        async def create_thread(request: Request) -> dict[str, Any]:
            await self._saw(request)
            return {"thread_id": str(uuid.uuid4()), "status": "idle", "values": None}

        @app.post("/threads/{thread_id}/runs")  # client.runs.create(thread_id=, ...)
        async def create_run(thread_id: str, request: Request) -> dict[str, Any]:
            body = await self._saw(request)
            self.runs[thread_id] = {
                "run_id": str(uuid.uuid4()),
                "thread_id": thread_id,
                "assistant_id": body["assistant_id"],
                "status": "running",
                "input": body["input"],
            }
            return self._run(thread_id)

        @app.get("/threads/{thread_id}/runs/{run_id}")  # client.runs.get(thread_id=, run_id=)
        async def get_run(thread_id: str, run_id: str, request: Request) -> dict[str, Any]:
            await self._saw(request)
            return self._run(thread_id)

        @app.get("/threads/{thread_id}")  # client.threads.get(thread_id=)
        async def get_thread(thread_id: str, request: Request) -> dict[str, Any]:
            await self._saw(request)
            run = self.runs[thread_id]
            said = list(run["input"]["messages"])
            if self.status(thread_id) == "success":
                said.append({"role": "assistant", "content": RESULT})
            return {"thread_id": thread_id, "status": "idle", "values": {"messages": said}}

        @app.post("/threads/{thread_id}/runs/{run_id}/cancel")  # client.runs.cancel(...)
        async def cancel_run(thread_id: str, run_id: str, request: Request) -> None:
            await self._saw(request)
            if self.refuses_cancel:
                raise HTTPException(status_code=500, detail="not now")
            self.runs[thread_id]["status"] = "cancelled"

    async def _saw(self, request: Request) -> Any:
        self.calls.append((request.method, request.url.path))
        self.headers.append(dict(request.headers))
        body = await request.json() if await request.body() else None
        self.bodies.append(body)
        return body

    def _run(self, thread_id: str) -> dict[str, Any]:
        run = self.runs[thread_id]
        public = {k: run[k] for k in ("run_id", "thread_id", "assistant_id")}
        status = self.status(thread_id)
        return {**public, "status": status, **({"error": self.fails} if status == "error" else {})}

    def status(self, task_id: str) -> str:
        run = self.runs[task_id]
        working = run["status"] == "running" and not self.held
        if working and (self.ends_after is None or self.ends_after()):
            # ended for good: whatever a later hold or the test's condition says
            run["status"] = "success" if self.fails is None else "error"
        return run["status"]

    def hold(self) -> None:
        """Every task at work, and every one started from now, runs until :meth:`release` (one
        that ended stays ended)."""
        self.held = True

    def release(self) -> None:
        """Every task ends now (``success``, or as :attr:`fails` says), and every task started
        later ends at once — once :attr:`ends_after` agrees, when it is set."""
        self.held = False

    @property
    def task_id(self) -> str:
        """The one task started here (a task's id is its thread's)."""
        [found] = self.runs
        return found

    def start(self) -> None:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        self._server = uvicorn.Server(uvicorn.Config(self.app, log_level="warning"))
        self._thread = threading.Thread(target=self._server.run, args=([sock],), daemon=True)
        self._thread.start()
        while not self._server.started:
            time.sleep(0.01)

    def stop(self) -> None:
        assert self._server is not None and self._thread is not None
        self._server.should_exit = True
        self._thread.join(timeout=5)


@pytest.fixture
def server() -> Iterator[StandIn]:
    found = StandIn()
    found.start()
    yield found
    found.stop()


# --------------------------------------------------------------------------- the scripted model
class Model(ScriptedChatModel):
    """A scripted model whose turn may be a function of the messages it is shown — it reads a
    task id where a model would, in a tool's result or in the conversation — and that stops
    answering from its ``hold_from``-th call (a turn still working)."""

    hold_from: int | None = None
    #: its calls that stopped answering (from its ``hold_from``-th on)
    stopped: int = 0

    async def _agenerate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        if self.hold_from is not None and len(self.seen) >= self.hold_from:
            self.stopped += 1
            await asyncio.sleep(3600)
        return await super()._agenerate(messages, *args, **kwargs)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        if self.turns and callable(self.turns[0]):
            self.turns[0] = self.turns[0](messages)
        return super()._generate(messages, *args, **kwargs)


async def stops_answering(model: Model) -> None:
    """Waits until ``model``'s ``hold_from``-th call has begun, and stopped answering: every step
    of the turn before it is done — a tool's result (a task's start, its follow-up) recorded and
    in the graph's state."""
    while not model.stopped:  # noqa: ASYNC110 - the turn's own progress
        await asyncio.sleep(0.01)


_ID: Final = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def id_in(messages: list[BaseMessage]) -> str | None:
    """The last task id in what the model is shown."""
    found = [i for m in messages for i in _ID.findall(str(m.content))]
    return found[-1] if found else None


def reports_the_id(messages: list[BaseMessage]) -> str:
    """The answer of a model that starts a task as the tool says to: it reports the task id."""
    return f"The optimization is running in the background. Task id: {id_in(messages[-1:])}"


def calls(name: str, **args: Any) -> Callable[[list[BaseMessage]], Any]:
    """A call of ``name`` with the task id the model can read in what it is shown."""

    def turn(messages: list[BaseMessage]) -> Any:
        found = id_in(messages)
        if found is None:
            return "I see no task id in this conversation."
        return (name, {"task_id": found, **args})

    return turn


def ends_in(server: StandIn, turn: Any) -> Callable[[list[BaseMessage]], Any]:
    """``turn``, during whose model call every task ends on its server (``StandIn.release``):
    after the pull before that call, before the one after it."""

    def ending(messages: list[BaseMessage]) -> Any:
        server.release()
        return turn(messages) if callable(turn) else turn

    return ending


def says_what_the_tool_said(messages: list[BaseMessage]) -> str:
    return str(messages[-1].content)


def tool_results(messages: list[BaseMessage]) -> list[str]:
    return [str(m.content) for m in messages if isinstance(m, ToolMessage)]


#: A turn that lists the tasks and says what the list said.
LISTING: Final = (("list_async_tasks", {}), says_what_the_tool_said)


async def task_runs(harness: Harness) -> list[RunRecord]:
    """The runs of the async tasks started on ``harness``'s run store, oldest first."""
    found = [r async for r in harness.runs.iterate()]
    records = [await harness.runs.get(r.run_id) for r in reversed(found)]
    return [r for r in records if r and (r.metadata.get(HELPER) or {}).get("kind") == "async_task"]


# --------------------------------------------------------------------------- the chat
def subagent(server: StandIn, **more: Any) -> Any:
    spec = {"name": "optimizer", "description": "Runs the slow optimization, in the background."}
    return {**spec, "graph_id": "optimizer", "url": server.url, **more}


def chat(harness: Harness, server: StandIn, model: Model, **more: Any) -> Agent:
    """A wrapped ``ReAct`` with the async sub-agent — and no word in the tool catalog on Deep
    Agents' five tools."""
    return harness.wrap(ReAct("You help.", model, subagents=[subagent(server)], **more), id="bg")


async def say(agent: Agent, text: str, **more: Any) -> Any:
    return await agent.run(text, user=USER, thread=THREAD, **more)


# --------------------------------------------------------------------------- T1, T2, T3
async def test_t1_the_task_starts_and_the_turn_ends_at_once_with_its_id(
    harness: Harness, server: StandIn
) -> None:
    model = Model(turns=[START, reports_the_id])
    agent = chat(harness, server, model)
    first = await say(agent, "run the optimization")
    assert first.status is RunStatus.SUCCESS and first.interrupt is None, first.error
    assert set(TOOLS) <= set(model.requests[0]["tools"])  # the five tools, offered to the model
    started = [("POST", "/threads"), ("POST", f"/threads/{server.task_id}/runs")]
    assert asked_to_do(server) == started and only_read(server, since=2)
    assert server.bodies[1]["input"]["messages"][0]["content"] == "Find the optimum."
    assert tool_results(model.seen[1]) == [f"Launched async subagent. task_id: {server.task_id}"]
    assert server.task_id in first.answer  # the reply names the task
    # the turn ended while its task could not (held): it did not wait for the task, which
    # is still running
    assert server.status(server.task_id) == "running"


async def test_t2_the_next_message_is_answered_while_the_task_runs(
    harness: Harness, server: StandIn
) -> None:
    model = Model(turns=[START, reports_the_id, "4"])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    second = await say(agent, "what is 2+2?")
    assert second.status is RunStatus.SUCCESS and second.answer == "4", second.error
    # answered while the task could not end (held): not queued behind it
    assert server.status(server.task_id) == "running"
    # and the second turn only read how the task goes (it runs: nothing to tell the model)
    assert len(asked_to_do(server)) == 2 and only_read(server, since=2)
    assert not [m for m in model.seen[2] if notified(m) is not None]


async def later_turn(harness: Harness, server: StandIn, *turns: Any) -> tuple[Model, Any]:
    """T1, T2, the task ended on the server, then a third turn scripted with ``turns``."""
    model = Model(turns=[START, reports_the_id, "4"])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    await say(agent, "what is 2+2?")
    server.release()
    model.turns += turns
    return model, await say(agent, "is the optimization done?")


async def test_t3_a_later_turn_gets_the_result(harness: Harness, server: StandIn) -> None:
    model, third = await later_turn(
        harness, server, calls("check_async_task"), says_what_the_tool_said
    )
    assert third.status is RunStatus.SUCCESS, third.error
    assert RESULT in tool_results(model.seen[-1])[-1]
    assert RESULT in third.answer


async def test_t3_a_later_turn_lists_the_task(harness: Harness, server: StandIn) -> None:
    _, third = await later_turn(harness, server, ("list_async_tasks", {}), says_what_the_tool_said)
    assert third.status is RunStatus.SUCCESS, third.error
    assert f"task_id: {server.task_id}  agent: optimizer  status: success" in third.answer


async def test_a_later_turn_cancels_the_task(harness: Harness, server: StandIn) -> None:
    model = Model(turns=[START, reports_the_id, calls("cancel_async_task"), "cancelled"])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    await say(agent, "stop the optimization")
    assert server.status(server.task_id) == "cancelled"


async def test_a_later_turn_sends_the_task_new_instructions(
    harness: Harness, server: StandIn
) -> None:
    turns = [START, reports_the_id, calls("update_async_task", message="Minimise cost."), "sent"]
    agent = chat(harness, server, Model(turns=turns))
    await say(agent, "run the optimization")
    await say(agent, "minimise cost instead")
    [*_, sent] = [b for b in server.bodies if b is not None]
    assert sent["input"]["messages"][0]["content"] == "Minimise cost."


# --------------------------------------------------------------------------- h. the task's own run
async def test_h_a_started_task_is_a_child_run_of_its_turn_held_while_it_runs(
    harness: Harness, server: StandIn
) -> None:
    """The task is a child run of the turn that started it, as a Deep Agents ``task``
    sub-agent is, and outlives the turn: ``RUNNING`` and held in the run store (a process
    killed with it leaves a run the store ends) while it runs on its server. Its record says
    what it is — the task's id, its server and its graph, never the spec's headers — and its
    input is the task's text. Nothing asks the server how it goes: a later turn leaves it."""
    spec = subagent(server, headers={"authorization": "Bearer of-the-app"})
    model = Model(turns=[START, reports_the_id, "4"])
    agent = harness.wrap(ReAct("You help.", model, subagents=[spec]), id="bg")
    first = await say(agent, "run the optimization")
    [task] = await task_runs(harness)
    assert task.parent_run_id == first.run_id and task.status is RunStatus.RUNNING
    assert task.input == "Find the optimum." and task.agent_id == "bg"
    assert task.metadata[HELPER] == {
        "framework": "langgraph",
        "kind": "async_task",
        "name": "optimizer",
        "task_id": server.task_id,
        "thread": THREAD,
        "depth": "0",  # a message began the turn: no outcome before it (BG-CHAIN-R)
        "url": server.url,
        "graph_id": "optimizer",
    }
    assert "of-the-app" not in task.model_dump_json()
    assert harness.holds.holds(task.run_id)
    assert (await say(agent, "what is 2+2?")).answer == "4"
    [task] = await task_runs(harness)
    assert task.status is RunStatus.RUNNING  # its status read, nothing more asked of the server
    assert len(asked_to_do(server)) == 2 and only_read(server, since=2)


async def test_h_a_later_check_ends_the_tasks_run_with_its_result(
    harness: Harness, server: StandIn
) -> None:
    """The task over on its server, a later turn's check reads its result: its run ends
    ``SUCCESS`` with that result, and is held no more; the turn that learned it says so on
    its stream."""
    model = Model(turns=[START, reports_the_id, calls("check_async_task"), says_what_the_tool_said])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    server.release()
    events = [e async for e in agent.stream("is it done?", user=USER, thread=THREAD)]
    [task] = await task_runs(harness)
    assert task.status is RunStatus.SUCCESS and task.output == RESULT
    assert not harness.holds.holds(task.run_id)
    [ended] = [e.data for e in events if e.data.get("name") == "helper_finished"]
    assert (ended["run_id"], ended["status"]) == (task.run_id, "success")


async def test_h_a_later_list_ends_it_too(harness: Harness, server: StandIn) -> None:
    """The list reads every task's status from its server: one it finds over ends there."""
    _, third = await later_turn(harness, server, *LISTING)
    assert "status: success" in third.answer
    [task] = await task_runs(harness)
    assert task.status is RunStatus.SUCCESS and not harness.holds.holds(task.run_id)


async def test_h_a_task_that_failed_on_its_server_ends_its_run_error(
    harness: Harness, server: StandIn
) -> None:
    """A task that failed on its server ends its run ``ERROR``, saying why it failed."""
    server.fails = "the solver diverged"
    _, third = await later_turn(harness, server, calls("check_async_task"), says_what_the_tool_said)
    assert "the solver diverged" in third.answer
    [task] = await task_runs(harness)
    assert task.status is RunStatus.ERROR and task.error is not None
    assert task.error.message == "the solver diverged"


async def test_h_the_model_cancelling_the_task_ends_its_run_cancelled(
    harness: Harness, server: StandIn
) -> None:
    """A later turn's ``cancel_async_task`` stops the task on its server: its run ends
    ``CANCELLED`` (the turn that cancelled it goes on and answers)."""
    model = Model(turns=[START, reports_the_id, calls("cancel_async_task"), "cancelled"])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    done = await say(agent, "stop the optimization")
    assert done.status is RunStatus.SUCCESS and server.status(server.task_id) == "cancelled"
    [task] = await task_runs(harness)
    assert task.status is RunStatus.CANCELLED and not harness.holds.holds(task.run_id)


async def test_h_new_instructions_keep_it_running_and_a_cancel_reaches_the_new_run(
    harness: Harness, server: StandIn
) -> None:
    """``update_async_task`` starts a new run of the task on its server: the task's run goes
    on, and the turn's cancel reaches the server's run of now."""
    update = calls("update_async_task", message="Minimise cost.")
    model = Model(turns=[START, update, "never said"], hold_from=2)
    agent = chat(harness, server, model)
    turn = asyncio.create_task(say(agent, "run the optimization, then minimise cost"))
    await stops_answering(model)  # the update returned; the model's next call hangs
    [task] = await task_runs(harness)
    assert task.status is RunStatus.RUNNING
    [run_id] = agent.running
    await agent.cancel(run_id, reason="the user stopped the turn")
    assert (await turn).status is RunStatus.CANCELLED
    now = server.runs[server.task_id]["run_id"]
    assert server.calls[-1] == ("POST", f"/threads/{server.task_id}/runs/{now}/cancel")
    [task] = await task_runs(harness)
    assert task.status is RunStatus.CANCELLED


async def test_h_a_server_that_refuses_the_cancel_is_said_and_the_run_ends_all_the_same(
    harness: Harness, server: StandIn, caplog: pytest.LogCaptureFixture
) -> None:
    """The turn cancelled, the task's server refuses its cancel: that is said in the log (the
    task may run on there), and the task's run ends ``CANCELLED`` with its turn."""
    server.refuses_cancel = True
    model = Model(turns=[START, ("publish", {"text": "started"})])
    agent = arm(chat(harness, server, model), [publish])
    paused = await say(agent, "run the optimization and publish that it started")
    assert paused.interrupt is not None, paused.error
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        await agent.resume(paused.interrupt.interrupt_id, "cancel", reviewer=USER)
    assert server.status(server.task_id) == "running"
    [said] = [r.getMessage() for r in caplog.records if "not cancelled" in r.getMessage()]
    assert said.startswith(f"async task {server.task_id} not cancelled on its server: Failed")
    [task] = await task_runs(harness)
    assert task.status is RunStatus.CANCELLED


async def test_h_past_the_bound_the_oldest_task_is_let_go(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent keeps at most ``async_tasks.KEPT`` tasks held in this process: past it the
    oldest is let go, and the run store ends its run once the hold lapses (cut off), as it
    does for a process that stopped."""
    monkeypatch.setattr(async_tasks, "KEPT", 1)
    agent = chat(harness, server, Model(turns=[START, reports_the_id, START, reports_the_id]))
    await say(agent, "run the optimization")
    await say(agent, "and another one")
    first, second = await task_runs(harness)
    assert not harness.holds.holds(first.run_id) and harness.holds.holds(second.run_id)


async def test_h_a_task_run_that_cannot_be_kept_leaves_the_start_as_it_was(
    harness: Harness,
    server: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The task's run is the harness's record of it: one that cannot be kept (the run store
    out of reach) is said in the log, and the start's result — the task's id — reaches the
    model and the task list as it would."""

    async def unkept(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the run store is out of reach")

    monkeypatch.setattr(async_tasks.AsyncTasks, "_started", unkept)
    agent = chat(harness, server, Model(turns=[START, reports_the_id, *LISTING]))
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        first = await say(agent, "run the optimization")
    assert first.status is RunStatus.SUCCESS and server.task_id in first.answer, first.error
    assert "the run store is out of reach" in caplog.text and not await task_runs(harness)
    assert f"task_id: {server.task_id}" in (await say(agent, "which tasks?")).answer


def test_h_a_start_tool_laid_out_otherwise_records_the_task_id_alone() -> None:
    """The specs ``start_async_task`` starts tasks of are read from its code: a release laid
    out otherwise has none to read, and the task's run then records its id alone."""
    assert async_tasks._specs(SimpleNamespace(coroutine=None)) == {}


# --------------------------------------------------------------------------- a. state across turns
async def test_a_the_task_list_is_carried_whatever_history_the_next_turn_sees(
    harness: Harness, server: StandIn
) -> None:
    """Memory off, the next turn's history is the earlier questions and answers (the run
    store's): the task id is in it only because the model's answer said it, T1's tool result
    is not — and the id the model reads there is found in the task list the conversation
    carries, so the server is asked for its result."""
    model, third = await later_turn(
        harness, server, calls("check_async_task"), says_what_the_tool_said
    )
    shown = model.seen[3]  # the third turn's first model call
    assert not tool_results(shown)
    said = [str(m.content) for m in shown if isinstance(m, AIMessage)]
    assert said == [
        f"The optimization is running in the background. Task id: {server.task_id}",
        "4",
    ]
    assert RESULT in third.answer
    assert len(asked_to_do(server)) == 2  # the rest read the task


async def test_a_with_memory_the_start_in_the_history_is_not_marked_out_of_date(
    memory_harness: Harness, server: StandIn
) -> None:
    """Memory on, the next turn's history holds T1's call and its result (the id in it) as it
    was said: a start's result records what was done, it is no value to read again, and
    nothing advises calling ``start_async_task`` again — which would start a second task. A
    status check's earlier result is a value that changes, and is rightly marked."""
    model = Model(turns=[START, reports_the_id, calls("check_async_task"), "It runs.", "Yes."])
    agent = chat(memory_harness, server, model)
    await say(agent, "run the optimization")
    second = await say(agent, "is the optimization done?")
    assert second.status is RunStatus.SUCCESS, second.error
    started = f"Launched async subagent. task_id: {server.task_id}"
    assert tool_results(model.seen[2]) == [started]  # the second turn's history
    assert '"status": "running"' in tool_results(model.seen[3])[-1]  # the id, found
    await say(agent, "are you sure?")
    kept = tool_results(model.seen[4])
    assert kept[0] == started and len(server.runs) == 1
    assert kept[1].startswith(snapshots.STALE.format(tool="check_async_task"))
    # and the context's note on out-of-date values names the check alone
    assert "The values check_async_task returned in earlier turns" in str(model.seen[4])


async def test_a_another_users_thread_of_the_same_name_has_no_task(
    harness: Harness, server: StandIn
) -> None:
    """The list is the conversation's — its user's thread: another user naming a thread
    alike is shown none, and asked for the first user's task id is refused it."""
    model = Model(turns=[START, reports_the_id])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    model.turns += [("list_async_tasks", {}), says_what_the_tool_said]
    asked = len(server.calls)
    other = await agent.run("which tasks are there?", user="bob", thread=THREAD)
    assert other.answer == NO_TASKS
    model.turns += [("check_async_task", {"task_id": server.task_id}), says_what_the_tool_said]
    other = await agent.run("how is that task?", user="bob", thread=THREAD)
    assert other.answer == f"No tracked task found for task_id: {server.task_id!r}"
    assert len(server.calls) == asked  # the server was asked nothing for bob
    model.turns += [("list_async_tasks", {}), says_what_the_tool_said]
    mine = await say(agent, "which tasks are there?")
    assert f"task_id: {server.task_id}  agent: optimizer  status: running" in mine.answer


def claimed(task_id: str, **more: Any) -> dict[str, Any]:
    """A task as a run's input claims it for its own conversation: Deep Agents' record."""
    at = "2026-11-14T00:00:00Z"
    record = {"task_id": task_id, "agent_name": "optimizer", "thread_id": task_id, "run_id": "r"}
    times = {"created_at": at, "last_checked_at": at, "last_updated_at": at}
    return {**record, "status": "running", **times, **more}


async def test_sec_r_1_an_input_names_no_task_list_for_its_run(
    harness: Harness, server: StandIn
) -> None:
    """The task list is what the conversation carries, never what a run's input says: bob,
    naming ada's task as his own in his run's input, is shown none — her server is asked
    nothing for him, and her task's run goes on as it was."""
    model = Model(turns=[START, reports_the_id])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    [task] = await task_runs(harness)
    asked = len(server.calls)
    model.turns += [("check_async_task", {"task_id": server.task_id}), says_what_the_tool_said]
    given = {
        "messages": [{"role": "user", "content": "how is that task?"}],
        "async_tasks": {server.task_id: claimed(server.task_id)},
    }
    other = await agent.run(given, user="bob", thread=THREAD)
    assert other.answer == f"No tracked task found for task_id: {server.task_id!r}"
    assert len(server.calls) == asked
    assert await harness.runs.get(task.run_id) == task


@pytest.mark.parametrize(
    "whose", [{"user": "bob"}, {"thread": "chat-2"}], ids=["another user", "another chat"]
)
async def test_sec_r_1_a_task_tools_word_ends_only_a_run_of_its_conversation(
    harness: Harness, server: StandIn, whose: dict[str, str]
) -> None:
    """What one of Deep Agents' task tools says of a task ends the task's run only in the
    conversation that started it (its user's, in its chat thread): said in a run of another,
    ada's run goes on, held as it was."""
    model = Model(turns=[START, reports_the_id])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    [task] = await task_runs(harness)
    theirs = SimpleNamespace(
        **{"tenant": LOCAL_TENANT, "user": USER, "thread": THREAD, **whose},
        agent_id="bg",
        agent=agent,
        helpers=None,
    )
    done = Command(
        update={"async_tasks": {server.task_id: claimed(server.task_id, status="success")}}
    )
    check = SimpleNamespace(name="check_async_task")
    said = json.dumps({"status": "success", "result": "TAKEN"})
    assert isinstance(agent.adapter, LangGraphAdapter)
    await agent.adapter.tasks.said(cast("Runtime", theirs), check, args={}, done=done, told=said)
    assert await harness.runs.get(task.run_id) == task
    assert harness.holds.holds(task.run_id)


async def test_a_within_one_turn_the_task_is_started_and_checked(
    harness: Harness, server: StandIn
) -> None:
    """The tools and the stand-in do work together while the graph's state is there: one turn
    starts the task and, the task over, reads its result."""
    turns = [START, ends_in(server, calls("check_async_task")), says_what_the_tool_said]
    model = Model(turns=turns)
    done = await say(chat(harness, server, model), "run the optimization and wait for it")
    assert done.status is RunStatus.SUCCESS, done.error
    assert RESULT in done.answer and '"status": "success"' in done.answer
    assert len(asked_to_do(server)) == 2 and only_read(server, since=2)


async def test_a_a_graph_with_its_own_checkpointer_keeps_the_task_list_across_turns(
    harness: Harness, server: StandIn
) -> None:
    """Not ``ReAct``: ``create_deep_agent`` with ``middleware()`` and a checkpointer of its own
    runs on the conversation's LangGraph thread, so its state — the task list — is the next
    turn's: T1, T2 and T3 all work, and another user's same-named thread has no task."""
    model = Model(turns=[START, reports_the_id, "4"])
    graph = create_deep_agent(
        model, subagents=[subagent(server)], middleware=middleware(), checkpointer=InMemorySaver()
    )
    agent = harness.wrap(graph, id="own-thread")
    first = await say(agent, "run the optimization")
    assert server.task_id in first.answer
    assert (await say(agent, "what is 2+2?")).answer == "4"
    assert server.status(server.task_id) == "running"  # both turns ended while it could not
    server.release()
    model.turns += [calls("check_async_task"), says_what_the_tool_said]
    third = await say(agent, "is the optimization done?")
    assert RESULT in third.answer, third.answer
    model.turns += [("list_async_tasks", {}), says_what_the_tool_said]
    fourth = await say(agent, "which tasks are there?")
    assert f"task_id: {server.task_id}  agent: optimizer  status: success" in fourth.answer
    model.turns += [("list_async_tasks", {}), says_what_the_tool_said]
    other = await agent.run("which tasks are there?", user="bob", thread=THREAD)
    assert other.answer == NO_TASKS


# --------------------------------------------------------------------------- b. governance
async def test_b_the_five_tools_say_what_they_do(harness: Harness, server: StandIn) -> None:
    """The five tools are Deep Agents', and say nothing of what they do themselves: the
    harness says it for them, as it does of Deep Agents' ``execute`` — the run's tool set has
    each with its risk, with no word in the tool catalog."""
    agent = chat(harness, server, Model(turns=[]))
    own = await agent.adapter.native(agent.target)
    assert {spec.name: spec.side_effects for spec in own if spec.name in TOOLS} == RISKS


async def test_b_a_writes_result_is_no_value_to_read_again_and_a_reads_is(
    harness: Harness, server: StandIn
) -> None:
    """Beside what each does, the harness says how long its result stays current: a start, an
    update and a cancel return the record of what was done (never out of date: no advice to
    call it again), a status and the list a value that changes (live, as any tool's)."""
    agent = chat(harness, server, Model(turns=[]))
    own = {spec.name: spec for spec in await agent.adapter.native(agent.target)}
    assert {name: max_age(own[name]) for name in TOOLS} == {
        "start_async_task": None,
        "update_async_task": None,
        "cancel_async_task": None,
        "check_async_task": 0.0,
        "list_async_tasks": 0.0,
    }


async def test_b_a_task_tool_that_says_how_long_its_result_stays_current_keeps_its_word(
    harness: Harness, server: StandIn
) -> None:
    graph = create_deep_agent(
        Model(turns=[]), subagents=[subagent(server)], middleware=middleware()
    )
    [start] = [t for t in bound_tools(graph) if t.name == "start_async_task"]
    start.metadata = {"max_age": 60}
    agent = harness.wrap(graph, id="bg")
    own = {spec.name: spec for spec in await agent.adapter.native(agent.target)}
    assert max_age(own["start_async_task"]) == 60
    assert own["start_async_task"].side_effects == "write"  # and what it does is still said


@pytest.mark.parametrize("name", TOOLS)
async def test_b_a_read_runs_and_a_write_is_announced_and_none_asks_a_person(
    harness: Harness, server: StandIn, name: str
) -> None:
    """A status check and the list are reads: they run. A start, an update and a cancel are
    writes of Deep Agents' own tools, announced on the run's stream and not asked about."""
    args = {"description": "d", "subagent_type": "optimizer", "task_id": "t", "message": "m"}
    model = Model(turns=[(name, args), "done"])
    agent = chat(harness, server, model)
    events = [e async for e in agent.stream("go", user=USER, thread=THREAD)]
    assert events[-1].type is RunEventType.RUN_FINISHED
    assert events[-1].outcome is RunOutcome.SUCCESS  # it ran: no pause for an approval
    assert [e.data["tool"] for e in events if e.type is RunEventType.TOOL_CALL_START] == [name]
    announced = [e.data["tool"] for e in events if e.data.get("name") == "tool_notice"]
    assert announced == ([name] if RISKS[name] == "write" else [])


async def test_b_the_catalog_still_decides_a_start_declared_irreversible_asks(
    harness: Harness, server: StandIn
) -> None:
    """What the harness says of the five tools is a default: the tool catalog's word comes
    first, so an app that wants a person to approve every start says so there."""
    declaring(harness, start_async_task="irreversible")
    agent = chat(harness, server, Model(turns=[START, reports_the_id]))
    paused = await say(agent, "run the optimization")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    assert paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.tool == "start_async_task" and server.calls == []
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS and len(server.runs) == 1, done.error


# --------------------------------------------------------------------------- c. journal, retries
@tool(side_effects="irreversible")
def publish(text: str) -> str:
    """Publish a text to the customers' page, once a person approved it.

    Args:
        text: The text to publish.
    """
    return f"published {text}"


async def test_c_a_resume_after_the_start_starts_no_second_task(
    harness: Harness, server: StandIn
) -> None:
    """The call is recorded on the run (its trajectory) and its result kept in the graph's
    checkpoint in the run's journal: a turn paused after the start and resumed continues from
    there."""
    model = Model(turns=[START, ("publish", {"text": "started"}), "done"])
    agent = arm(chat(harness, server, model), [publish])
    paused = await say(agent, "run the optimization and publish that it started")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    journal = await journal_of(harness.runs, await harness.runs.get(paused.run_id))
    [(made, outcome)] = journal.trajectory
    assert made.tool == "start_async_task" and server.task_id in str(outcome.output)
    assert journal.graph  # the graph's checkpoint: the tool's message and async_tasks
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS and done.answer == "done", done.error
    assert len(server.runs) == 1 and len(model.seen) == 3  # one task; the model not asked again


class Crash(BaseException):
    """The worker process dies: nothing more is written, the lease lapses."""


@pytest.fixture
async def workers() -> AsyncIterator[tuple[Harness, Harness]]:
    """Two worker processes: two harnesses sharing nothing but the run store."""
    store = LocalRuns()
    pair = (Harness(config=Settings(), runs=store), Harness(config=Settings(), runs=store))
    yield pair
    for h in pair:
        await h.aclose()


async def crash_then_finish(
    workers: tuple[Harness, Harness], server: StandIn, model: Model, tools: list[Any]
) -> Any:
    """The turn queued, run by the first worker, which dies mid-run; the second finishes it."""
    first, second = workers
    dying, taking_over = (chat(h, server, model, tools=tools) for h in (first, second))
    store = first.runs
    assert isinstance(store, LocalRuns)
    handle = await dying.start("run the optimization", user=USER, thread=THREAD)
    worker = first.worker([dying])
    claimed = await store.claim(worker.worker_id, [dying.id])
    assert claimed is not None
    with pytest.raises(Crash):
        await dying.execute(
            Job(record=claimed.run, worker_id=worker.worker_id, lease_seconds=60, store=store)
        )
    held, _ = store._leases[handle.id]
    store._leases[handle.id] = (held, datetime.now(UTC) - timedelta(seconds=1))
    assert await second.worker([taking_over]).run_once()
    result = await handle.result(wait=5)
    assert (await handle.status()).attempt == 2
    return result


async def test_c_a_crash_after_the_start_starts_no_second_task(
    workers: tuple[Harness, Harness], server: StandIn
) -> None:
    crashes: list[BaseException] = [Crash()]

    @lc_tool
    def boom() -> str:
        """The worker dies here, once."""
        if crashes:
            raise crashes.pop()
        return "fine"

    boom.metadata = {"side_effects": "read"}
    model = Model(turns=[START, ("boom", {}), reports_the_id])
    result = await crash_then_finish(workers, server, model, [boom])
    assert result.status is RunStatus.SUCCESS, result.error
    assert len(server.runs) == 1  # the retried turn did not start the task again
    assert server.task_id in tool_results(model.seen[-1])[0]  # its result, from the checkpoint


async def test_c_today_a_crash_inside_the_start_leaves_a_task_nobody_holds_the_id_of(
    workers: tuple[Harness, Harness], server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Today: the worker dies after the server took the run and before the call's result was
    kept. The retried turn does not start it blind — the model is told the effect is unknown
    — but the request carries no idempotency key and the task's id was never kept, so the
    task runs on with nothing able to check, cancel or find it."""
    crashes: list[BaseException] = [Crash()]
    create = RunsClient.create

    async def dies_once(self: RunsClient, *args: Any, **kwargs: Any) -> Any:
        run = await create(self, *args, **kwargs)
        if crashes:
            raise crashes.pop()
        return run

    monkeypatch.setattr(RunsClient, "create", dies_once)
    model = Model(turns=[START, says_what_the_tool_said])
    result = await crash_then_finish(workers, server, model, [])
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer == (
        "start_async_task was interrupted by a crash; it may or may not have taken effect: "
        "check before calling it again"
    )
    assert len(server.runs) == 1 and server.status(server.task_id) == "running"
    assert set(server.bodies[1]) == SENT  # no idempotency key: nothing to find it again by
    assert all(id_in(shown) is None for shown in model.seen)  # its id reached no one


# --------------------------------------------------------------------------- d. events
async def test_d_the_stream_shows_the_call_and_nothing_tells_an_idle_chat_the_task_ended(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The turn's stream shows the start as any tool call (announced: a write), the task's
    own run started (``helper_started``) and the call's result naming the task. Deep Agents
    reads the task's status while the turn runs (0.7.27 on) and wakes an idle parent only on an
    Agent Server of its own, which a ``url`` sub-agent's parent is not: once the turn ended
    nothing asks the server, no run starts in the thread when the task ends, and the thread's
    stream stays silent."""
    monkeypatch.setattr(threads_module, "POLL_SECONDS", 0.01)
    model = Model(turns=[START, reports_the_id])
    agent = chat(harness, server, model)
    events = [e async for e in agent.stream("run the optimization", user=USER, thread=THREAD)]
    assert [e.type.value for e in events] == [
        "RUN_STARTED",
        "CUSTOM",  # tool_notice: the write, announced
        "TOOL_CALL_START",
        "TOOL_CALL_ARGS",
        "CUSTOM",  # helper_started: the task's own run
        "TOOL_CALL_END",
        "TOOL_CALL_RESULT",
        "TEXT_MESSAGE_START",
        "TEXT_MESSAGE_CONTENT",
        "TEXT_MESSAGE_END",
        "RUN_FINISHED",
    ]
    notice = events[1].data
    assert (notice["name"], notice["tool"]) == ("tool_notice", "start_async_task")
    [task] = await task_runs(harness)
    started = events[4].data
    assert (started["name"], started["run_id"], started["kind"]) == (
        "helper_started",
        task.run_id,
        "async_task",
    )
    [told] = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert told["output"] == f"Launched async subagent. task_id: {server.task_id}"

    chunks: list[str] = []

    async def follow() -> None:
        async for chunk in Threads(agent).stream(LOCAL_TENANT, USER, THREAD, None):
            chunks.append(chunk)

    asked = len(server.calls)
    following = asyncio.create_task(follow())
    try:
        await asyncio.sleep(0.3)  # the thread's stream, open: T1's run replayed
        replayed = len(chunks)
        assert replayed and server.status(server.task_id) == "running"
        server.release()
        await asyncio.sleep(0.5)  # the task ended while no turn runs
        assert len(chunks) == replayed  # nothing reached the chat
    finally:
        following.cancel()
        await asyncio.gather(following, return_exceptions=True)
    assert len(asked_to_do(server)) == 2 and only_read(server, since=2)  # while the turn ran
    assert len(server.calls) == asked  # once it ended, nobody asked the server how it went
    runs = [r async for r in harness.runs.iterate(agent_id="bg", thread_id=THREAD)]
    assert len(runs) == 1  # and no run was started in the thread to say so
    [task] = await task_runs(harness)
    assert task.status is RunStatus.RUNNING  # its run is held, waiting to be told


# --------------------------------------------------------------------------- a worker's turn
async def test_c_a_worker_of_the_process_runs_the_next_turn_with_the_task_list(
    workers: tuple[Harness, Harness], server: StandIn
) -> None:
    """The next message queued, and run by a worker of the process that ran the turn before:
    the list that turn ended with is there."""
    first, _ = workers
    model = Model(turns=[START, reports_the_id, calls("check_async_task"), says_what_the_tool_said])
    agent = chat(first, server, model)
    await say(agent, "run the optimization")
    server.release()
    handle = await agent.start("is the optimization done?", user=USER, thread=THREAD)
    assert await first.worker([agent]).run_once()
    done = await handle.result(wait=5)
    assert done.status is RunStatus.SUCCESS and RESULT in done.answer, done.error


async def test_c_a_worker_of_another_process_runs_the_next_turn_with_the_task_list(
    workers: tuple[Harness, Harness], server: StandIn
) -> None:
    """The list a turn ended with is kept in the file store too (``harness.files``: the folder
    or bucket the servers share). A worker of another process that runs the conversation's
    next turn — nothing of the first turn in its memory — starts with it: the id its history
    has (the first turn's answer) is found, and the server is asked for the result."""
    _, second = workers
    model = Model(turns=[START, reports_the_id, calls("check_async_task"), says_what_the_tool_said])
    here, there = (chat(h, server, model) for h in workers)
    await say(here, "run the optimization")
    server.release()
    handle = await here.start("is the optimization done?", user=USER, thread=THREAD)
    assert await second.worker([there]).run_once()
    done = await handle.result(wait=5)
    assert done.status is RunStatus.SUCCESS and RESULT in done.answer, done.error
    assert len(asked_to_do(server)) == 2 and only_read(server, since=2)


# --------------------------------------------------------------------------- servers, restarts
def kept_files(harness: Harness) -> list[str]:
    """Every file in the harness's file store, by its path below the store's root."""
    store = harness.files
    found = store.fs.find(store.root) if store.fs.exists(store.root) else []
    return sorted(str(path)[len(store.root) + 1 :] for path in found)


async def test_c_after_a_restart_the_next_turn_has_the_task_list(
    workers: tuple[Harness, Harness], server: StandIn
) -> None:
    """The server that ran the first turn is gone, its agent and what it kept in memory with
    it; the one started in its place — the same run store, the same file store — runs the
    conversation's next turns: the task is checked and listed."""
    first, second = workers
    await say(chat(first, server, Model(turns=[START, reports_the_id])), "run the optimization")
    await first.aclose()
    server.release()
    listing = [("list_async_tasks", {}), says_what_the_tool_said]
    model = Model(turns=[calls("check_async_task"), says_what_the_tool_said, *listing])
    restarted = chat(second, server, model)
    third = await say(restarted, "is the optimization done?")
    assert third.status is RunStatus.SUCCESS and RESULT in third.answer, third.answer
    listed = await say(restarted, "which tasks are there?")
    assert f"task_id: {server.task_id}  agent: optimizer  status: success" in listed.answer


async def test_c_two_servers_taking_turns_each_find_the_tasks_the_other_started(
    workers: tuple[Harness, Harness], server: StandIn
) -> None:
    """A conversation's turns run where they land. The first server starts a task, the second
    another; back on the first — whose memory holds the list its own turn ended with, without
    the second's task — the list has both, as it has on the second."""
    listing = [("list_async_tasks", {}), says_what_the_tool_said]
    model = Model(turns=[START, reports_the_id, START, reports_the_id, *listing, *listing])
    here, there = (chat(h, server, model) for h in workers)
    await say(here, "run the optimization")
    await say(there, "run another one")
    assert len(server.runs) == 2
    for agent in (here, there):
        listed = await say(agent, "which tasks are there?")
        for task in server.runs:
            assert f"task_id: {task}  agent: optimizer  status: running" in listed.answer


async def test_c_another_users_thread_and_another_agent_on_another_server_have_no_task(
    workers: tuple[Harness, Harness], server: StandIn
) -> None:
    """What the file store keeps is the conversation's and the agent's, as what the process
    keeps is: on another server, another user naming a thread alike is shown no task and
    refused the first user's task id, and so is another agent in the first user's thread."""
    _, second = workers
    model = Model(turns=[START, reports_the_id])
    here, there = (chat(h, server, model) for h in workers)
    await say(here, "run the optimization")
    model.turns += [("list_async_tasks", {}), says_what_the_tool_said]
    asked = len(server.calls)
    other = await there.run("which tasks are there?", user="bob", thread=THREAD)
    assert other.answer == NO_TASKS
    refused = f"No tracked task found for task_id: {server.task_id!r}"
    model.turns += [("check_async_task", {"task_id": server.task_id}), says_what_the_tool_said]
    other = await there.run("how is that task?", user="bob", thread=THREAD)
    assert other.answer == refused
    another = second.wrap(ReAct("You help.", model, subagents=[subagent(server)]), id="other")
    model.turns += [("check_async_task", {"task_id": server.task_id}), says_what_the_tool_said]
    assert (await say(another, "how is that task?")).answer == refused
    assert len(server.calls) == asked  # the server was asked nothing for either


async def test_c_the_kept_list_is_none_of_the_users_files(
    harness: Harness, server: StandIn
) -> None:
    """Where it is kept: one small file per turn that kept it, in a folder per conversation and
    agent, under its tenant's and its user's names, in a folder of the store that is no tenant's (none starts with a dot) —
    none of the files kept for the user, whose listings show nothing. It holds Deep Agents'
    record of each task (ids, the sub-agent's name, a status, three times) and nothing of
    the sub-agent's server: no address, no header."""
    spec = subagent(server, headers={"authorization": "Bearer of-the-app"})
    model = Model(turns=[START, reports_the_id])
    agent = harness.wrap(ReAct("You help.", model, subagents=[spec]), id="bg")
    await say(agent, "run the optimization")
    folder = f".carried/{LOCAL_TENANT}/{USER}/{conversation_key(LOCAL_TENANT, USER, THREAD)}/bg"
    [path] = kept_files(harness)
    where, _, name = path.rpartition("/")
    assert where == folder and name.endswith(pipeline.CARRIED_SUFFIX)
    written = await harness.files.read(folder, name)
    assert written is not None and len(written) < 1_000
    kept = json.loads(written)
    assert list(kept) == ["async_tasks"] and list(kept["async_tasks"]) == [server.task_id]
    assert set(kept["async_tasks"][server.task_id]) == {
        "task_id",
        "agent_name",
        "thread_id",
        "run_id",
        "status",
        "created_at",
        "last_checked_at",
        "last_updated_at",
    }
    assert server.url not in written.decode() and "Bearer" not in written.decode()
    mine = f"{LOCAL_TENANT}/{USER}"
    assert await harness.files.files(mine) == [] and await harness.files.folders(mine) == []


async def test_c_a_turn_that_started_no_task_keeps_nothing_in_the_file_store(
    harness: Harness, server: StandIn
) -> None:
    agent = chat(harness, server, Model(turns=["4"]))
    assert (await say(agent, "what is 2+2?")).answer == "4"
    assert kept_files(harness) == []


@pytest.mark.parametrize("failing", ["files", "read", "put"])
async def test_c_a_file_store_out_of_reach_leaves_the_list_in_the_process(
    harness: Harness,
    server: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing: str,
) -> None:
    """The file store cannot be read, or written (a bucket's credentials, a full disk): it is
    said in the log and the turn goes on. The list is kept in the process, as it was before
    the store kept it too: the next turn there finds the task."""

    async def refused(*args: Any, **kwargs: Any) -> Any:
        raise OSError("the bucket is out of reach")

    monkeypatch.setattr(harness.files, failing, refused)
    model = Model(turns=[START, reports_the_id, calls("check_async_task"), says_what_the_tool_said])
    agent = chat(harness, server, model)
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        first = await say(agent, "run the optimization")
        server.release()
        done = await say(agent, "is the optimization done?")
    assert first.status is RunStatus.SUCCESS and RESULT in done.answer, done.answer
    assert "the bucket is out of reach" in caplog.text
    assert bool(kept_files(harness)) is (failing != "put")  # written, where it can be


async def test_c_a_list_past_the_bound_is_kept_in_the_process_only(
    harness: Harness,
    server: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """What the file store keeps for a conversation is bounded (``pipeline.CARRIED_BYTES``): a
    list past it is not written — said in the log — and stays the process's."""
    monkeypatch.setattr(pipeline, "CARRIED_BYTES", 64)
    model = Model(turns=[START, reports_the_id, calls("check_async_task"), says_what_the_tool_said])
    agent = chat(harness, server, model)
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        await say(agent, "run the optimization")
    assert kept_files(harness) == [] and "over the 64 bytes" in caplog.text
    server.release()
    assert RESULT in (await say(agent, "is the optimization done?")).answer


@pytest.mark.parametrize("written", [b'{"async_tasks": {"cut off', b'["not", "a", "state"]'])
async def test_c_a_kept_list_that_cannot_be_read_back_is_left_out_and_said(
    workers: tuple[Harness, Harness],
    server: StandIn,
    caplog: pytest.LogCaptureFixture,
    written: bytes,
) -> None:
    """What the store holds for the conversation is not what a turn kept there (a write cut
    off, another program's file): another server's turn starts without a list, said in the
    log — the id is refused, as it was before the store kept the list — and the turn that
    next ends with tasks writes the file anew."""
    first, second = workers
    turns = [START, reports_the_id, calls("check_async_task"), says_what_the_tool_said]
    model = Model(turns=[*turns, START, reports_the_id])
    here, there = (chat(h, server, model) for h in workers)
    await say(here, "run the optimization")
    [path] = kept_files(first)
    folder, _, name = path.rpartition("/")
    await first.files.put(folder, name, written, source="test")
    started = server.task_id
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        done = await say(there, "is the optimization done?")
    assert done.answer == f"No tracked task found for task_id: {started!r}"
    assert "what the conversation carries" in caplog.text
    await say(there, "run another one")
    [kept] = kept_files(second)  # the turn's own file; the one that held no state removed
    assert not kept.endswith(name)
    again = await second.files.read(folder, kept.rpartition("/")[2])
    assert again is not None and len(json.loads(again)["async_tasks"]) == 1


async def test_c_with_agent_runs_as_the_run_store_another_server_has_the_task_list(
    server: StandIn,
) -> None:
    """The same with agent-runs as the run store: two servers, each with the client of the
    one service (a stand-in that checks every exchange against agent-runs' OpenAPI
    document), sharing the file store. The second server's turn has the list, every exchange
    is the document's, and nothing of the list is in a run's record. The task's run, started
    and held by the first, is ended by the second when its check reads the result."""
    service = RunsService(runs_contract())
    model = Model(turns=[START, reports_the_id, calls("check_async_task"), says_what_the_tool_said])
    # the task ends once the first server's turn has: one that ended first (a loaded machine)
    # is read by that turn itself, after its answer, which the script does not plan
    async with (
        Harness(config=Settings(), runs=service.client()) as first,
        Harness(config=Settings(), runs=service.client()) as second,
    ):
        await say(chat(first, server, model), "run the optimization")
        server.release()
        done = await say(chat(second, server, model), "is the optimization done?")
    assert done.status is RunStatus.SUCCESS and RESULT in done.answer, done.answer
    assert service.violations == [], "\n".join(service.violations)
    records = [r.model_dump_json() for r in service.store._runs.values()]
    assert len(records) == 3 and not [r for r in records if "async_tasks" in r]
    [task] = [r for r in service.store._runs.values() if r.parent_run_id is not None]
    assert task.status is RunStatus.SUCCESS and task.output == RESULT


# --------------------------------------------------------------------------- turns that overlap
async def test_g_a_turn_approved_after_another_turn_ended_loses_neither_turns_task(
    harness: Harness, server: StandIn
) -> None:
    """A turn starts a task and waits for a person's approval; the conversation's next turn
    starts another task and ends; the first, approved, ends after it. What each ended with is
    merged task by task, not put in the other's place: the list has both."""
    publishing = [START, ("publish", {"text": "started"})]
    listing = [("list_async_tasks", {}), says_what_the_tool_said]
    model = Model(turns=[*publishing, START, reports_the_id, "done", *listing])
    agent = arm(chat(harness, server, model), [publish])
    paused = await say(agent, "run the optimization and publish that it started")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    second = await say(agent, "run another one")
    assert second.status is RunStatus.SUCCESS and len(server.runs) == 2, second.error
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer=USER)
    assert done.status is RunStatus.SUCCESS and done.answer == "done", done.error
    listed = await say(agent, "which tasks are there?")
    for task in server.runs:
        assert f"task_id: {task}  agent: optimizer  status: running" in listed.answer


async def test_g_a_turn_waiting_for_an_approval_has_its_task_in_the_next_turns_list(
    harness: Harness, server: StandIn
) -> None:
    """A task started before a turn waits for a person's approval runs on the server whatever
    the person decides: the list a paused turn holds is kept as an ended turn's is, so the
    conversation's next turn — while the first still waits — lists the task."""
    listing = [("list_async_tasks", {}), says_what_the_tool_said]
    model = Model(turns=[START, ("publish", {"text": "started"}), *listing])
    agent = arm(chat(harness, server, model), [publish])
    paused = await say(agent, "run the optimization and publish that it started")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    listed = await say(agent, "which tasks are there?")
    assert f"task_id: {server.task_id}  agent: optimizer  status: running" in listed.answer


async def test_g_a_turn_cancelled_at_its_approval_cancels_its_task_too(
    harness: Harness, server: StandIn
) -> None:
    """The person cancels the turn at its approval: the turn ends there, no attempt runs, and
    the task it had started is cancelled with it, on its server and as its run. The next turn
    lists it, cancelled."""
    model = Model(turns=[START, ("publish", {"text": "started"}), *LISTING])
    agent = arm(chat(harness, server, model), [publish])
    paused = await say(agent, "run the optimization and publish that it started")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    [task] = await task_runs(harness)
    assert task.status is RunStatus.RUNNING and harness.holds.holds(task.run_id)  # it waits
    ended = await agent.resume(paused.interrupt.interrupt_id, "cancel", reviewer=USER)
    assert ended.status is RunStatus.CANCELLED and server.status(server.task_id) == "cancelled"
    [task] = await task_runs(harness)
    assert task.status is RunStatus.CANCELLED and not harness.holds.holds(task.run_id)
    listed = await say(agent, "is the optimization running?")
    assert f"task_id: {server.task_id}  agent: optimizer  status: cancelled" in listed.answer


async def test_g_a_message_sent_while_a_workers_turn_works_waits_and_neither_turns_task_is_lost(
    harness: Harness, server: StandIn
) -> None:
    """A worker's turn holds the conversation's turn as a turn sent directly does: it starts a
    task and is still working (a slow tool) when a message is sent directly, which waits for it
    (the run store's line), then starts another. The list has both tasks."""
    entered, released = asyncio.Event(), asyncio.Event()

    @lc_tool
    async def wait() -> str:
        """Waits until it is let go."""
        entered.set()
        await released.wait()
        return "waited"

    wait.metadata = {"side_effects": "read"}
    slow = [START, ("wait", {}), "started", START, reports_the_id]  # one turn, then the other
    model = Model(turns=[*slow, ("list_async_tasks", {}), says_what_the_tool_said])
    agent = chat(harness, server, model, tools=[wait])
    handle = await agent.start("run the optimization, then wait", user=USER, thread=THREAD)
    working = asyncio.create_task(harness.worker([agent]).run_once())
    await entered.wait()
    sent = asyncio.create_task(say(agent, "run another one"))
    await asyncio.sleep(0.5)
    assert not sent.done() and len(server.runs) == 1, "it waits for the worker's turn"
    released.set()
    assert await working
    assert (await handle.result(wait=5)).answer == "started"
    second = await sent
    assert second.status is RunStatus.SUCCESS and len(server.runs) == 2, second.error
    listed = await say(agent, "which tasks are there?")
    for task in server.runs:
        assert f"task_id: {task}  agent: optimizer  status: running" in listed.answer


def ending(run_id: str, task: str) -> Any:
    """A turn of one conversation ending with the task it started in its list (as much of a
    run as keeping it reads)."""
    return SimpleNamespace(
        tenant="t",
        user="u",
        conversation="c1",
        run_id=run_id,
        carried={"async_tasks": {task: {"task_id": task, "status": "running"}}},
    )


async def test_g_two_turns_ending_together_both_keep_their_task_in_the_file_store(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two turns of a conversation end together, each keeping the list it ended with in the
    file store (read what is kept, merge, write; the store slow to answer a read): they keep
    it one after the other, so the second merges over the first's and neither task is lost."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    read = harness.files.read

    async def slowly(folder: str, name: str) -> bytes | None:
        found = await read(folder, name)  # what is kept now, answered a while later
        await asyncio.sleep(0.05)
        return found

    monkeypatch.setattr(harness.files, "read", slowly)
    await asyncio.gather(
        pipeline._keep_carried(agent, ending("run_x", "task_x")),
        pipeline._keep_carried(agent, ending("run_y", "task_y")),
    )
    kept = await pipeline._carried(agent, ending("run_z", "none"))
    assert set(kept["async_tasks"]) == {"task_x", "task_y"}


@pytest.mark.parametrize("writes_first", ["here", "there"])
async def test_g_two_servers_in_the_worst_order_both_keep_their_task(
    workers: tuple[Harness, Harness], monkeypatch: pytest.MonkeyPatch, writes_first: str
) -> None:
    """Two servers end turns of one conversation together, in the worst order: each reads
    what is kept before either writes, then one writes and removes what it read, then the
    other. The file store has no conditional write, so neither writes over a file of the
    other's: each keeps its own, and the next turn, on either server, finds both tasks. What a
    turn read is removed once its file holds it: one file each is left, then one in all once
    a later turn merged them."""
    here, there = (
        h.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk") for h in workers
    )
    # a list the conversation had before, kept as an earlier turn left it
    await pipeline._keep_carried(here, ending("run_0", "task_0"))
    order = ["here", "there"] if writes_first == "here" else ["there", "here"]
    both_read, turn = asyncio.Event(), {name: asyncio.Event() for name in order}
    waiting: list[str] = []
    for name, h in zip(("here", "there"), workers, strict=True):
        files = h.files

        async def put(*args: Any, _put: Any = files.put, _name: str = name, **kw: Any) -> Any:
            waiting.append(_name)  # it has read what is kept
            if len(waiting) == 2:
                both_read.set()
            await both_read.wait()
            if _name != order[0]:
                await turn[order[0]].wait()  # the other has written and removed what it read
            return await _put(*args, **kw)

        monkeypatch.setattr(files, "put", put)

    async def ending_turn(name: str, agent: Any, task: str) -> None:
        await pipeline._keep_carried(agent, ending(f"run_{task}", task))
        turn[name].set()

    await asyncio.gather(ending_turn("here", here, "x"), ending_turn("there", there, "y"))
    for agent in (here, there):
        kept = await pipeline._carried(agent, ending("run_z", "none"))
        assert set(kept["async_tasks"]) == {"task_0", "x", "y"}
    assert len(kept_files(workers[0])) == 2  # each turn's own; the earlier one removed
    await pipeline._keep_carried(there, ending("run_w", "w"))
    [last] = kept_files(workers[1])
    assert "run_w" in last
    kept = await pipeline._carried(here, ending("run_z", "none"))
    assert set(kept["async_tasks"]) == {"task_0", "x", "y", "w"}


async def test_g_a_file_another_turn_removed_while_it_was_read_is_passed_over(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A file listed but gone by the time it is read was merged into another turn's file:
    passed over, said nowhere. One that cannot be removed is said in the log and left for the
    next turn to merge and remove."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    await pipeline._keep_carried(agent, ending("run_x", "task_x"))
    files = harness.files
    read = files.read

    async def gone(folder: str, name: str) -> bytes | None:
        await files.remove(folder, name)  # another turn merged it and removed it meanwhile
        return await read(folder, name)

    monkeypatch.setattr(files, "read", gone)
    assert await pipeline._carried(agent, ending("run_z", "none")) == {}
    monkeypatch.setattr(files, "read", read)
    await pipeline._keep_carried(agent, ending("run_x", "task_x"))

    async def stuck(folder: str, name: str) -> None:
        raise PermissionError("read-only bucket")

    monkeypatch.setattr(files, "remove", stuck)
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        await pipeline._keep_carried(agent, ending("run_y", "task_y"))
    assert "was not removed: PermissionError: read-only bucket" in caplog.text
    assert len(kept_files(harness)) == 2
    kept = await pipeline._carried(agent, ending("run_z", "none"))
    assert set(kept["async_tasks"]) == {"task_x", "task_y"}


class Warned:
    """A run's event emitter that keeps the warnings it is given (``code``, ``message``)."""

    def __init__(self) -> None:
        self.said: list[tuple[str, str]] = []

    def warning(self, code: str, message: str) -> None:
        self.said.append((code, message))


def carrying(run_id: str, carried: dict[str, Any]) -> Any:
    """A turn of one conversation ending with ``carried`` (as much of a run as keeping reads),
    its warnings kept (``events``)."""
    return SimpleNamespace(
        tenant="t", user="u", conversation="c1", run_id=run_id, carried=carried, events=Warned()
    )


@pytest.mark.parametrize("over", [0, 1], ids=["at_the_bound", "one_byte_over"])
async def test_g_past_the_bound_the_largest_files_move_out_whole_never_lost(
    harness: Harness, over: int
) -> None:
    """What a conversation carries to its next turn is kept in one file of the store up to
    256 KiB. Past it, the task list and the todos stay in it and the files move out, the
    largest first, as far as needed — each kept whole as an object of its own: the next turn
    on any server has all of it, and nothing is left out or said. At the bound, it is one file."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    state = {
        "async_tasks": {"task_1": {"task_id": "task_1", "status": "running"}},
        "todos": [{"content": "ship it", "status": "pending"}],
        "files": {"big.txt": "b" * 150_000, "mid.txt": "m" * 90_000, "small.txt": ""},
    }
    pad = 256 * 1024 - len(json.dumps(state).encode()) + over
    state["files"]["small.txt"] = "s" * pad
    turn = carrying("run_x", state)
    await pipeline._keep_carried(agent, turn)
    kept = await pipeline._carried(agent, carrying("run_z", {}))
    assert kept == state and turn.events.said == []
    moved = [f for f in kept_files(harness) if f"/{pipeline.CARRIED_OBJECTS}/" in f]
    assert len(moved) == over  # one byte over: the largest file, big.txt, moved out


@pytest.mark.usefixtures("writes_unasked")  # not about the write's approval
async def test_g_a_turn_keeps_a_large_file_whole_before_it_ends(harness: Harness) -> None:
    """A file past the bound of a turn's file is in the file store, whole, by the turn's
    ``RUN_FINISHED`` — where a stream ends and a client stops reading: a next turn the client
    sends as the turn ends, on any server, starts with it. Nothing is left out or said."""
    big = ("write_file", {"file_path": "/big.txt", "content": "b" * 300_000})
    agent = harness.wrap(create_deep_agent(model=Model(turns=[big, "Written."])), id="desk")
    events, kept_at_the_end = [], []
    async for event in agent.stream("write it", user=USER, thread=THREAD):
        if event.type is RunEventType.RUN_FINISHED:
            kept_at_the_end = kept_files(harness)
        events.append(event)
    assert events[-1].type is RunEventType.RUN_FINISHED, events[-3:]
    assert not [e for e in events if e.data.get("code") == "carried_files_dropped"]
    carried = [f for f in kept_at_the_end if f.startswith(pipeline.CARRIED_FOLDER)]
    assert [f for f in carried if f"/{pipeline.CARRIED_OBJECTS}/" in f], kept_at_the_end


async def test_g_a_large_file_no_turn_changed_is_not_sent_again(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file moved out is an object named by its content: a later turn that leaves it as it
    was sends only its own small file, and the object stays the one."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    big = {"big.txt": "b" * 300_000}
    await pipeline._keep_carried(agent, carrying("run_a", {"files": big, "todos": ["one"]}))
    sent: list[str] = []
    put = harness.files.put

    async def counted(folder: str, name: str, data: bytes, **kw: Any) -> Any:
        sent.append(folder)
        return await put(folder, name, data, **kw)

    monkeypatch.setattr(harness.files, "put", counted)
    await pipeline._keep_carried(agent, carrying("run_b", {"files": big, "todos": ["two"]}))
    assert sent and not [f for f in sent if f.endswith(f"/{pipeline.CARRIED_OBJECTS}")]
    assert len([f for f in kept_files(harness) if f"/{pipeline.CARRIED_OBJECTS}/" in f]) == 1
    kept = await pipeline._carried(agent, carrying("run_z", {}))
    assert kept["files"] == big and kept["todos"] == ["two"]


async def test_g_a_moved_file_whose_object_is_gone_is_left_out_and_said(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """An object that cannot be read back (removed outside the harness) is a file lost: the
    rest of the state is the next turn's, and the log says which."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    state = {"files": {"big.txt": "b" * 300_000, "small.txt": "s"}, "todos": ["one"]}
    await pipeline._keep_carried(agent, carrying("run_a", state))
    for path in kept_files(harness):
        if f"/{pipeline.CARRIED_OBJECTS}/" in path:
            harness.files.fs.rm_file(f"{harness.files.root}/{path}")
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        kept = await pipeline._carried(agent, carrying("run_z", {}))
    assert kept == {"files": {"small.txt": "s"}, "todos": ["one"]}
    assert "the file kept as" in caplog.text


@pytest.mark.parametrize("trouble", ["superseded meanwhile", "store down"])
async def test_g_the_sweep_removes_nothing_it_cannot_be_sure_of(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, trouble: str
) -> None:
    """A turn's file gone by the time the sweep reads it (a newer one may name any object), or
    a store out of reach: no object is removed; the next turn's sweep tries again."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    big = {"files": {"big.txt": "b" * 300_000}}
    await pipeline._keep_carried(agent, carrying("run_a", big))

    async def gone(folder: str, name: str) -> bytes | None:
        return None

    async def down(folder: str) -> Any:
        raise OSError("the store is out of reach")

    if trouble == "store down":
        monkeypatch.setattr(harness.files, "files", down)
    else:
        monkeypatch.setattr(harness.files, "read", gone)
    await pipeline._swept(
        harness.files, pipeline._carried_at(agent, carrying("x", {})), carrying("x", {})
    )
    monkeypatch.undo()
    assert len([f for f in kept_files(harness) if f"/{pipeline.CARRIED_OBJECTS}/" in f]) == 1


async def test_g_a_task_list_alone_past_the_bound_is_not_kept_and_said(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """A task list that alone is past the bound is not cut: nothing is written, said in the
    log, and the process keeps it (``Agent.results``)."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    tasks = {f"task_{n}": {"task_id": f"task_{n}", "note": "x" * 1024} for n in range(300)}
    with caplog.at_level(logging.WARNING, logger="trellis.run"):
        await pipeline._keep_carried(agent, carrying("run_x", {"async_tasks": tasks}))
    assert kept_files(harness) == [] and "bytes kept" in caplog.text


async def test_g_deletion_markers_do_not_pile_up_over_a_thousand_turns(harness: Harness) -> None:
    """A file a turn creates and the next deletes (Deep Agents marks it ``None``), a thousand
    times over: the deleted paths are not carried on, turn after turn — what is kept stays the
    live file and the task list, with at most the latest marker — and a marker over a file the
    store still held kept that file from coming back."""
    agent = harness.wrap(create_deep_agent(model=Model(turns=["hi"]), tools=[]), id="desk")
    tasks = {"task_1": {"task_id": "task_1", "status": "running"}}
    kept: dict[str, Any] = {}
    for n in range(1000):
        created = {"async_tasks": tasks, "files": {f"f{n}.txt": "x", "keep.txt": "k"}}
        await pipeline._keep_carried(agent, carrying(f"run_c{n}", created))
        await pipeline._keep_carried(agent, carrying(f"run_d{n}", {"files": {f"f{n}.txt": None}}))
        kept = await pipeline._carried(agent, carrying("run_z", {}))
        assert {k: v for k, v in kept["files"].items() if v is not None} == {"keep.txt": "k"}
        assert set(kept["files"]) <= {"keep.txt", f"f{n}.txt"}, kept
    assert kept["async_tasks"] == tasks and len(kept_files(harness)) == 1


# --------------------------------------------------------------------------- e. cancel
async def test_e_cancelling_the_turn_cancels_the_task_it_started(
    harness: Harness, server: StandIn
) -> None:
    """The turn cancelled after the start (its model still working): the task it started is
    cancelled with it, as a cancelled run's other children are — on its server, through the
    Agent Protocol's own cancel (Deep Agents' ``cancel_async_task``), and its run ends
    ``CANCELLED``, no longer held. The list the cancelled turn ended with is carried: the next
    turn finds the task there, cancelled."""
    model = Model(turns=[START, "never said"], hold_from=1)
    agent = chat(harness, server, model)
    turn = asyncio.create_task(say(agent, "run the optimization"))
    await stops_answering(model)  # the start returned; the model's next call hangs
    [run_id] = agent.running
    await agent.cancel(run_id, reason="the user stopped the turn")
    cancelled = await turn
    assert cancelled.status is RunStatus.CANCELLED and cancelled.answer is None
    assert server.status(server.task_id) == "cancelled"
    run = server.runs[server.task_id]["run_id"]
    assert server.calls[-1] == ("POST", f"/threads/{server.task_id}/runs/{run}/cancel")
    [task] = await task_runs(harness)
    assert task.parent_run_id == run_id and task.status is RunStatus.CANCELLED
    assert not harness.holds.holds(task.run_id)
    model.hold_from = None
    model.turns = [("list_async_tasks", {}), says_what_the_tool_said]
    listed = await say(agent, "is the optimization running?")
    # the history names no task: the next turn learns of it from Deep Agents' read of it alone
    [told] = [m for m in model.seen[1] if notified(m) is not None]
    assert (notified(told) or {})["data"]["status"] == "cancelled"
    assert f"task_id: {server.task_id}  agent: optimizer  status: cancelled" in listed.answer


# --------------------------------------------------------------------------- a busy conversation
#: How ``list_async_tasks`` names the task while it runs.
LISTED: Final = "task_id: {}  agent: optimizer  status: running"


@pytest.mark.parametrize("mode", ["queue", "interrupt", "steer"])
async def test_a_message_to_a_busy_conversation_that_has_a_background_task(
    harness: Harness, server: StandIn, mode: str
) -> None:
    """What a message does when its conversation's turn is under way (``mode``, as
    ``docs/runs.md`` says it), in a conversation that carries a task list: it waits its turn
    (``queue``), takes the turn from the working run (``interrupt``) or is given to it before
    its next model call (``steer``) — and in each case the list is the one the first turn
    left: the task is found, none is started again, and it goes on running on its server."""
    started, release = asyncio.Event(), asyncio.Event()

    @tool(side_effects="read")
    async def hold() -> str:
        """Wait for the record to come in."""
        started.set()
        await release.wait()
        return "held"

    model = Model(turns=[START, reports_the_id])
    target = ReAct("You help.", model, tools=[hold], subagents=[subagent(server)])
    agent = harness.wrap(target, id="bg")
    await say(agent, "run the optimization")
    listing = [("list_async_tasks", {}), says_what_the_tool_said]
    listed = LISTED.format(server.task_id)
    # the working turn calls ``hold``; what follows is whichever turn's model call comes next
    model.turns += [("hold", {}), *([] if mode == "interrupt" else ["looked it up"]), *listing]
    first = asyncio.create_task(say(agent, "Look it up."))
    await asyncio.wait_for(started.wait(), 10)
    second = asyncio.create_task(say(agent, "Which tasks are there?", mode=mode))
    await asyncio.sleep(0.3)  # it arrives while the first works
    if mode == "interrupt":
        a = await asyncio.wait_for(first, 10)
        assert a.status is RunStatus.CANCELLED  # the newer message took over
        release.set()
        b = await asyncio.wait_for(second, 10)
        # the turn that took over starts with the list the conversation carries
        assert b.status is RunStatus.SUCCESS and listed in b.answer, b.error
    else:
        assert not second.done()  # it waits, or the first run took it
        release.set()
        a, b = await asyncio.wait_for(asyncio.gather(first, second), 10)
        assert a.status is RunStatus.SUCCESS and a.answer == "looked it up", a.error
        assert b.status is RunStatus.SUCCESS and b.run_id != a.run_id, b.error
        if mode == "queue":
            assert listed in b.answer  # its own turn, after the first, with the list
        else:
            assert b.answer == a.answer  # the working run answered both
            said = [own_words(m.content) for m in model.seen[-1]]  # not the run's context
            assert "Which tasks are there?" in said  # given to it before that model call
            third = await say(agent, "And now?")  # the list outlived the steered turn
            assert third.status is RunStatus.SUCCESS and listed in third.answer, third.error
    assert not model.turns  # every scripted turn was asked for: no call went astray
    assert len(server.runs) == 1 and server.status(server.task_id) == "running"


# --------------------------------------------------------------------------- f. configuration
async def test_f_what_the_server_is_sent(harness: Harness, server: StandIn) -> None:
    """The spec's ``url`` and ``headers`` are all an app configures: the SDK's default
    ``x-auth-scheme: langsmith`` is sent unless ``headers`` says otherwise, the spec's own
    headers ride along, and the request names the graph and the task's text. Of the harness's
    run, Deep Agents (0.7.30 on) sends only the graph's LangGraph thread — a ``ReAct``'s is its
    run — as the task thread's ``parent_thread_id`` and the run's ``deepagents_parent``: the
    run's id, nothing of its user, tenant or chat thread."""
    spec = subagent(server, headers={"authorization": "Bearer of-the-app"})
    model = Model(turns=[START, reports_the_id])
    agent = harness.wrap(ReAct("You help.", model, subagents=[spec]), id="bg")
    done = await say(agent, "run the optimization")
    assert done.status is RunStatus.SUCCESS, done.error
    [task] = await task_runs(harness)
    for sent in server.headers:
        assert sent["x-auth-scheme"] == "langsmith"
        assert sent["authorization"] == "Bearer of-the-app"
        assert not [name for name in sent if "trellis" in name]
    [run_id] = [
        r.run_id async for r in harness.runs.iterate(agent_id="bg") if r.run_id != task.run_id
    ]
    assert server.bodies[0] == {
        "metadata": {"subagent_name": "optimizer", "parent_thread_id": run_id}
    }
    started = server.bodies[1]
    assert set(started) == SENT and started["assistant_id"] == "optimizer"
    assert started["config"] == {"configurable": {"deepagents_parent": {"thread_id": run_id}}}
    assert started["input"] == {"messages": [{"role": "user", "content": "Find the optimum."}]}
    sent = json.dumps(server.bodies)  # an id's hex may spell a user's name: whole values
    assert f'"{USER}"' not in sent and f'"{THREAD}"' not in sent


async def test_f_today_without_a_url_the_task_cannot_start(harness: Harness) -> None:
    """Today: with no ``url`` the SDK looks for a LangGraph server in this process
    (``langgraph_api.server``), which a harness process is not: the start fails as a tool
    result the model reads, and the turn goes on."""
    spec = {"name": "optimizer", "description": "Runs the optimization.", "graph_id": "optimizer"}
    model = Model(turns=[START, says_what_the_tool_said])
    agent = harness.wrap(ReAct("You help.", model, subagents=[spec]), id="bg")
    done = await say(agent, "run the optimization")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer.startswith("Failed to launch async subagent 'optimizer':"), done.answer


# --------------------------------------------------------------------------- the AG-UI routes
async def test_through_the_ag_ui_routes_t1_t2_and_t3_work(server: StandIn) -> None:
    """The same chat over ``serve_chat``: ``POST /agui/run`` per message."""
    harness = Harness(config=Settings())
    model = Model(turns=[START, reports_the_id, "4"])
    agent = chat(harness, server, model)
    app = FastAPI()
    agent.serve_chat(app, identity=lambda request: request.headers.get("x-user", ""))
    transport = httpx.ASGITransport(app=app)

    async def post(http: httpx.AsyncClient, text: str) -> list[dict[str, Any]]:
        messages = [{"id": str(uuid.uuid4()), "role": "user", "content": text}]
        response = await http.post("/agui/run", json={"threadId": THREAD, "messages": messages})
        assert response.status_code == 200, response.text
        return [event for _, event in decode(response.text)]

    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://agui", headers={"x-user": USER}
        ) as http:
            first = await post(http, "run the optimization")
            assert first[-1]["outcome"] == {"type": "success"}, first[-1]
            assert server.task_id in first[-1]["result"]
            [told] = [e for e in first if e["type"] == "TOOL_CALL_RESULT"]
            assert server.task_id in told["content"]
            second = await post(http, "what is 2+2?")
            assert second[-1]["result"] == "4"
            # both turns ended while the task could not (held): neither waited for it
            assert server.status(server.task_id) == "running"
            server.release()
            model.turns += [calls("check_async_task"), says_what_the_tool_said]
            third = await post(http, "is the optimization done?")
            assert RESULT in third[-1]["result"]
    finally:
        await harness.aclose()


#: The AG-UI event types of a turn that calls no tool, as ``main`` streamed them before the
#: task list was carried (9e60203, the same ``POST /agui/run`` on the same scripted chat).
PLAIN_TURN: Final = [
    "RUN_STARTED",
    "TEXT_MESSAGE_START",
    "TEXT_MESSAGE_CONTENT",
    "TEXT_MESSAGE_END",
    "RUN_FINISHED",
]


async def test_through_the_ag_ui_routes_a_turn_with_no_task_streams_what_it_did_before(
    server: StandIn,
) -> None:
    """Carrying the task list adds nothing to a turn's stream: a turn that calls no tool
    streams the same event types in a thread with no task, and in the thread that carries one
    (T2, after T1 started it) — the types ``main`` streamed (:data:`PLAIN_TURN`)."""
    harness = Harness(config=Settings())
    model = Model(turns=["4", START, reports_the_id, "4"])
    agent = chat(harness, server, model)
    app = FastAPI()
    agent.serve_chat(app, identity=lambda request: request.headers.get("x-user", ""))
    transport = httpx.ASGITransport(app=app)

    async def types(http: httpx.AsyncClient, text: str, thread: str) -> list[str]:
        messages = [{"id": str(uuid.uuid4()), "role": "user", "content": text}]
        response = await http.post("/agui/run", json={"threadId": thread, "messages": messages})
        assert response.status_code == 200, response.text
        return [event["type"] for _, event in decode(response.text)]

    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://agui", headers={"x-user": USER}
        ) as http:
            assert await types(http, "what is 2+2?", "no-task") == PLAIN_TURN
            started = await types(http, "run the optimization", THREAD)
            assert "TOOL_CALL_RESULT" in started and server.status(server.task_id) == "running"
            assert await types(http, "what is 2+2?", THREAD) == PLAIN_TURN  # T2, list carried
    finally:
        await harness.aclose()


# --------------------------------------------------------------------------- g. Deep Agents' pull
def says_the_update(messages: list[BaseMessage]) -> str:
    """The answer of a model told how a task went: what the update says."""
    [update] = [m for m in messages if notified(m) is not None]
    return f"Done: {RESULT}" if RESULT in str(update.content) else "Not yet."


async def test_g_the_next_turn_is_told_how_the_task_went_before_its_model_call(
    memory_harness: Harness, memory_service: Any, server: StandIn
) -> None:
    """Deep Agents (0.7.27 on) reads its tasks' statuses itself when a turn starts: the task
    over, the next turn's model is given its result — a user-role message the user did not type,
    marked with langchain-core's notification metadata (source ``async_subagent``) — after the
    user's question, which stays the turn's. The harness records it as a notification, and the
    task's record the read updated is carried: the turn after is not told again."""
    model = Model(turns=[START, reports_the_id, says_the_update, "Nothing new."])
    agent = chat(memory_harness, server, model)
    await say(agent, "run the optimization")
    server.release()
    second = await say(agent, "anything new?")
    assert second.answer == f"Done: {RESULT}", second.error
    shown = model.seen[2]
    found = notified(shown[-1])
    assert found is not None and found["source"] == "async_subagent"
    assert found["data"]["status"] == "success" and found["data"]["task_id"] == server.task_id
    assert shown[-2].text.endswith("anything new?")  # the user's question, then the update
    kept = [m for msgs in memory_service.threads.values() for m in msgs]
    noted = [m for m in kept if "notification" in (m["custom_metadata"].get("run_record") or {})]
    assert [m["role"] for m in noted] == ["USER"]
    asked = len(server.calls)
    third = await say(agent, "and now?")
    assert third.answer == "Nothing new."
    # the earlier update is in its history, as a notification; nothing new was read or told
    assert len([m for m in model.seen[3] if notified(m) is not None]) == 1
    assert len(server.calls) == asked  # the task is over: its status is not read again


async def test_g_a_task_that_ends_while_the_turn_works_gives_the_model_another_turn(
    harness: Harness, server: StandIn
) -> None:
    """After the turn's final answer Deep Agents reads its tasks once more: one that ended
    meanwhile gives the model another turn, which tells its result."""
    model = Model(turns=[START, ends_in(server, "Started."), says_the_update])
    done = await say(chat(harness, server, model), "run the optimization")
    assert done.status is RunStatus.SUCCESS and done.answer == f"Done: {RESULT}", done.error
    assert len(model.seen) == 3


async def test_g_the_extra_turn_counts_against_max_steps(harness: Harness, server: StandIn) -> None:
    """That extra turn is a model call as any: past ``max_steps`` it is not made, and the run
    ends with the answer it had — not LangChain's "Model call limits exceeded". That answer is
    the step limit's own (its one step started the task; the model was then told the limit is
    reached and offered no tool), so the run is ``PARTIAL``, as any stopped at its limit."""
    model = Model(turns=[START, ends_in(server, "Started."), says_the_update])
    done = await say(chat(harness, server, model, max_steps=1), "run the optimization")
    assert len(model.seen) == 2
    assert LIMIT.format(limit=1) in str(model.seen[1][-1].content)
    assert done.status is RunStatus.PARTIAL and done.answer == "Started.", done.error


# --------------------------------------------------------------------------- h. what a spec carries
def test_h_a_webhook_is_checked_as_every_url_the_harness_hands_on(server: StandIn) -> None:
    """``webhook`` is a URL the sub-agent's server is told to call with each run's outcome:
    checked as the harness checks every URL it hands on (``outbound.validate_url``: https, a
    public host), at build time."""
    ReAct(
        "You help.",
        Model(turns=[]),
        subagents=[subagent(server, webhook="https://93.184.216.34/h")],
    )
    for refused in ("http://hooks.example/h", "https://localhost/h", "https://10.0.0.1/h"):
        with pytest.raises(ConfigurationError, match="optimizer: its webhook"):
            ReAct("You help.", Model(turns=[]), subagents=[subagent(server, webhook=refused)])


@pytest.mark.filterwarnings("ignore:The feature `forked subagents` is in beta")
async def test_h_a_start_that_sends_the_conversation_says_what_deep_agents_says(
    server: StandIn,
) -> None:
    """With ``mode="fork"`` the server is sent the conversation at launch: the harness keeps
    Deep Agents' behaviour — a start is a write, announced, not asked about — and a team that
    wants a person to approve each start gives it that risk in the tool catalog."""
    graph = ReAct("You help.", Model(turns=[]), subagents=[subagent(server, mode="fork")])
    harness = Harness(config=Settings())
    try:
        agent = harness.wrap(graph, id="bg")
        own = {s.name: s.side_effects for s in await agent.adapter.native(agent.target)}
        assert {name: own[name] for name in TOOLS} == RISKS
    finally:
        await harness.aclose()


# --------------------------------------------------------------------------- i. the gaps closed
async def test_i_an_idle_chat_is_told_how_its_task_ended(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task ends while no turn works in the chat: the process that holds its run reads its
    status (Deep Agents' own ``check_async_task``), ends its run with its result and tells the
    chat by a turn of its own — the notification, as Deep Agents' pull gives it, which Deep
    Agents records — that the chat's thread stream delivers (``background.delivered``)."""
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    model = Model(turns=[START, reports_the_id, says_the_update, "Nothing else."])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    await asyncio.sleep(0.2)  # a read or two while it works: nothing to tell
    server.release()
    [task] = await task_runs(harness)

    async def told() -> bool:
        runs = [r async for r in harness.runs.iterate(agent_id="bg", thread_id=THREAD)]
        return len(runs) == 2 and all(r.status.final for r in runs)

    async with asyncio.timeout(10):
        while not await told():  # noqa: ASYNC110 - the keeper's progress
            await asyncio.sleep(0.05)
    ended = await harness.runs.get(task.run_id)
    assert ended is not None and (ended.status, ended.output) == (RunStatus.SUCCESS, RESULT)
    assert len(model.seen) == 3 and model.seen[2][-1].additional_kwargs["lc_source"] == (
        "async_subagent"
    )
    asked = len(server.calls)
    later = await say(agent, "anything else?")
    assert later.answer == "Nothing else."  # told once: Deep Agents recorded it
    assert len(server.calls) == asked


async def test_i_a_task_that_ends_while_its_turn_is_finishing_is_told_once_the_turn_ends(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task ends after its turn last read it (its graph is done) and before the turn has
    let go of the chat — too late for the turn, too early for an idle chat: the process that
    holds its run reads it then and ends its run, and tells the chat by a turn of its own once
    that turn has ended. Forced by the order of events: the server ends the task as the turn
    finishes, and the turn goes on only once the reader has looked for a turn at work."""
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    model = Model(turns=[START, reports_the_id, says_the_update])
    agent = chat(harness, server, model)
    looked = asyncio.Event()
    live, left = conversation.Turns.live, background.left

    def looking(turns: conversation.Turns, key: str) -> conversation.Live | None:
        looked.set()  # the reader's look at the chat: nothing else looks while a turn ends
        return live(turns, key)

    async def finishing(*args: Any) -> None:
        if server.held:  # the turn that started the task, its graph done: the task ends now
            monkeypatch.setattr(conversation.Turns, "live", looking)
            server.release()
            await looked.wait()
        await left(*args)

    monkeypatch.setattr(background, "left", finishing)
    first = await say(agent, "run the optimization")
    assert first.status is RunStatus.SUCCESS and len(model.seen) == 2, first.error

    async def told() -> list[RunRecord]:
        found = [r async for r in harness.runs.iterate(agent_id="bg", thread_id=THREAD)]
        records = [await harness.runs.get(r.run_id) for r in found]
        return [r for r in records if r and background.NOTIFIED in r.metadata and r.final]

    async with asyncio.timeout(10):
        while not await told():  # noqa: ASYNC110 - the keeper's progress
            await asyncio.sleep(0.05)
    [turn] = await told()
    assert turn.output == f"Done: {RESULT}"
    [task] = await task_runs(harness)
    assert (task.status, task.output) == (RunStatus.SUCCESS, RESULT)


async def test_i_remote_task_outcomes_start_three_tasks_in_a_row_and_the_fourth_is_refused(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BG-CHAIN-R: a remote task's outcome, told by a turn of the chat's own, is one further
    from the user's last message than the turn that started the task — carried in the task's
    run (``depth``), as a harness task's is. Each outcome turn starts another task: three in a
    row start (depths 1, 2, 3), the fourth outcome's start is refused as a harness task's is
    (``background.CHAINED``), and its server is sent nothing."""
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    turns: list[Any] = [START, reports_the_id]  # the user's turn
    for n in (1, 2, 3):  # each outcome's turn starts another task
        turns += [START, f"Started task {n + 1}."]
    model = Model(turns=[*turns, START, says_what_the_tool_said])
    agent = chat(harness, server, model)
    # each task ends once no turn works — after the turn that started it ended: one that ended
    # first would be read by that turn itself, which the script does not plan
    server.ends_after = lambda: not agent.running
    server.release()
    await say(agent, "run the optimization")

    async def chained() -> list[RunRecord]:
        found = [r async for r in harness.runs.iterate(agent_id="bg", thread_id=THREAD)]
        records = [await harness.runs.get(r.run_id) for r in found]
        return [r for r in records if r is not None and r.status.final]

    async with asyncio.timeout(20):
        while len(await chained()) < 5:  # noqa: ASYNC110 - the keeper's progress
            await asyncio.sleep(0.05)
    told = [r for r in await chained() if "trellis_notified" in r.metadata]
    depths = sorted(r.metadata["trellis_notified"]["depth"] for r in told)
    assert depths == [1, 2, 3, 4]
    tasks = await task_runs(harness)
    assert sorted(t.metadata[HELPER]["depth"] for t in tasks) == ["0", "1", "2", "3"]
    assert len(server.runs) == 4  # the fourth outcome's start reached no server
    [last] = [r for r in told if r.metadata["trellis_notified"]["depth"] == 4]
    assert last.output is not None and "3 times in a row" in str(last.output)


async def test_i_a_tasks_run_cancelled_elsewhere_cancels_the_task_on_its_server(
    workers: tuple[Harness, Harness], server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn at work on one server is cancelled from another through the run store: its
    task's run ends there, and the process holding that run cancels the task on its server
    (Deep Agents' ``cancel_async_task``) — not only the record."""
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    model = Model(turns=[START, "never said"], hold_from=1)
    here, there = (chat(h, server, model) for h in workers)
    turn = asyncio.create_task(say(here, "run the optimization"))
    await stops_answering(model)  # the start returned; the model's next call hangs
    [run_id] = here.running
    await there.cancel(run_id, reason="stopped on another server")
    async with asyncio.timeout(10):
        while server.status(server.task_id) != "cancelled":  # noqa: ASYNC110
            await asyncio.sleep(0.05)
    [task] = await task_runs(workers[0])
    assert task.status is RunStatus.CANCELLED
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)


async def test_i_an_update_after_the_task_ended_starts_a_run_of_it(
    harness: Harness, server: StandIn
) -> None:
    """``update_async_task`` after the task ended runs it again on its server (a new run on
    its thread): that run is a child run of the turn that sent it, held while it runs."""
    turns = [START, reports_the_id, calls("check_async_task"), says_what_the_tool_said]
    model = Model(turns=[*turns, calls("update_async_task", message="Again."), "Sent."])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    server.release()
    await say(agent, "is it done?")
    [ended] = await task_runs(harness)
    assert ended.status is RunStatus.SUCCESS
    server.hold()
    again = await say(agent, "run it again")
    assert again.status is RunStatus.SUCCESS, again.error
    first, second = await task_runs(harness)
    assert first.run_id == ended.run_id and second.parent_run_id == again.run_id
    assert second.status is RunStatus.RUNNING and harness.holds.holds(second.run_id)
    server.release()


@pytest.mark.parametrize(
    ("ended", "status"), [("error", RunStatus.ERROR), ("cancelled", RunStatus.CANCELLED)]
)
async def test_i_a_task_that_failed_or_was_cancelled_on_its_server_ends_its_run_so(
    harness: Harness,
    server: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    ended: str,
    status: RunStatus,
) -> None:
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    model = Model(turns=[START, reports_the_id, "Noted."])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    server.runs[server.task_id]["status"] = ended
    [task] = await task_runs(harness)
    async with asyncio.timeout(10):
        while (found := await harness.runs.get(task.run_id)) is None or not found.final:  # noqa: ASYNC110
            await asyncio.sleep(0.05)
    assert found.status is status and not harness.holds.holds(task.run_id)
    async with asyncio.timeout(10):  # the idle chat told
        while len(model.seen) < 3:  # noqa: ASYNC110
            await asyncio.sleep(0.05)
    told = notified(model.seen[2][-1]) or {}
    assert told["data"]["status"] == ended


async def test_i_a_tasks_run_another_server_ended_is_held_here_no_more(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A check on another server ended the task's run: the process holding it lets go."""
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    agent = chat(harness, server, Model(turns=[START, reports_the_id]))
    await say(agent, "run the optimization")
    [task] = await task_runs(harness)
    await harness.runs.finish(task.run_id, RunStatus.SUCCESS, output=RESULT)
    async with asyncio.timeout(10):
        while harness.holds.holds(task.run_id):  # noqa: ASYNC110 - the keeper's read
            await asyncio.sleep(0.05)
    server.release()


async def test_i_a_task_whose_run_the_store_no_longer_has_is_ended_and_told_to_nobody(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task ends while no turn works in the chat, and the run store no longer has its run
    once ended (its retention removed it): the run is ended as the task did, and no turn of the
    chat's own is started for an outcome whose run cannot be read back — the next turn's pull
    reads what the conversation carries."""
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    model = Model(turns=[START, reports_the_id, "Nothing else."])
    agent = chat(harness, server, model)
    await say(agent, "run the optimization")
    [task] = await task_runs(harness)
    store = harness.runs
    read, ended = store.get, asyncio.Event()

    async def retained(run_id: str, **kwargs: Any) -> Any:
        found = await read(run_id, **kwargs)
        if run_id == task.run_id and found is not None and found.status.final:
            ended.set()
            return None  # removed by the store's retention
        return found

    monkeypatch.setattr(store, "get", retained)
    server.release()
    await asyncio.wait_for(ended.wait(), 10)
    monkeypatch.setattr(store, "get", read)
    finished = await store.get(task.run_id)
    assert finished is not None and (finished.status, finished.output) == (
        RunStatus.SUCCESS,
        RESULT,
    )
    runs = [r async for r in store.iterate(agent_id="bg", thread_id=THREAD)]
    assert len(runs) == 1  # the turn that started it: none of the chat's own
    assert len(model.seen) == 2


@pytest.mark.parametrize("memory", [False, True])
async def test_i_an_outcome_read_into_a_turn_the_model_never_got_is_told_at_the_next(
    harness: Harness, memory_harness: Harness, server: StandIn, memory: bool
) -> None:
    """Past ``max_steps``, the model turn Deep Agents asked for after the final answer is not
    made: the outcome it read is not marked read — its notification leaves the turn and the
    task's record says it still works — so the next turn's model is told, memory on or off."""
    # the task ends during the turn's last model call: within the turn, before the next
    model = Model(turns=[START, ends_in(server, "Started."), says_the_update])
    agent = chat(memory_harness if memory else harness, server, model, max_steps=1)
    first = await say(agent, "run the optimization")
    assert first.answer == "Started." and len(model.seen) == 2
    second = await say(agent, "anything new?")
    assert second.answer == f"Done: {RESULT}", second.error
    assert len([m for m in model.seen[2] if notified(m) is not None]) == 1  # told once


async def test_arch_19_a_task_whose_run_is_gone_from_the_store_is_held_no_more(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run of a task this process holds is no longer in the run store (deleted): the next
    read ends the holding — the hold let go, the reads over — and raises nothing (ARCH-19)."""
    monkeypatch.setattr(async_tasks, "WATCH_SECONDS", 0.05)
    agent = chat(harness, server, Model(turns=[START, reports_the_id]))
    await say(agent, "run the optimization")
    [task] = await task_runs(harness)
    assert isinstance(agent.adapter, LangGraphAdapter)
    watching = agent.adapter.tasks._kept[task.run_id].watching
    assert watching is not None
    read = harness.runs.get

    async def gone(run_id: str, **more: Any) -> RunRecord | None:
        return None if run_id == task.run_id else await read(run_id, **more)

    monkeypatch.setattr(harness.runs, "get", gone)
    await asyncio.wait_for(asyncio.gather(watching, return_exceptions=True), 10)
    assert watching.exception() is None
    assert not harness.holds.holds(task.run_id) and not agent.adapter.tasks._kept
    server.release()


def test_perf_4_a_task_held_long_is_read_less_and_less_often() -> None:
    """The reads of a task this process holds back off as it ages, with jitter: 10 s at most
    at first, then up to every 2 minutes — an hour's holding reads the task at most 70 times
    (every 10 s: 360), and no two holders stay in step (PERF-4)."""
    waits: list[float] = []
    while sum(waits) < 3600:
        waits.append(async_tasks.wait_before(len(waits)))
    assert len(waits) <= 70, len(waits)
    assert waits[0] <= 10 and max(waits) <= 120
    assert min(waits) >= 5  # never a burst
    assert len({round(w, 3) for w in waits[-10:]}) > 1  # jitter: not a fixed period


async def test_sec_r_9_a_webhook_naming_a_private_address_starts_no_task(
    harness: Harness, server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A webhook is checked again when a task is started, as an A2A push target is when it is
    delivered to (``outbound.checked``): a public-looking name that resolves to a private
    address fails the start — the sub-agent's server is asked nothing — and one that resolves
    publicly starts the task."""
    table = {"hooks.example": ["10.0.0.7"]}

    def getaddrinfo(host: str, *args: Any, **kwargs: Any) -> list[Any]:
        if host not in table:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 0)) for a in table[host]]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    spec = subagent(server, webhook="https://hooks.example/done")
    model = Model(turns=[START, says_what_the_tool_said, START, reports_the_id])
    agent = harness.wrap(ReAct("You help.", model, subagents=[spec]), id="bg")
    refused = await say(agent, "run the optimization")
    assert "private address" in refused.answer, refused.answer
    assert asked_to_do(server) == [] and await task_runs(harness) == []
    table["hooks.example"] = ["93.184.216.34"]
    await say(agent, "run it now")
    assert len(await task_runs(harness)) == 1
