"""``without={"results"}``: the harness's layer over a large tool result off, on every arm (the
adapters' table, ``tests.support.adapters.ARMS``). A tool's result past the harness's cut
(``tools.results.MAX_CHARS``) reaches the framework whole, so its own handling applies — Deep
Agents' (``ReAct``, which is built on it, and a Deep Agents graph) saves it to its files and
its own ``read_file`` reads it; Kimi Code cuts it at its own limit; every other arm's model
reads it whole. Nothing is kept in the run for the model, neither ``read_file`` nor
``query_result`` is offered, nothing the model is sent names them, Claude Code's own limit on
an MCP result is left at its default, and a call of a reader is refused as an unoffered tool's.
The chat surface's results routes still serve the whole result by its call."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI, Request
from langchain.agents import create_agent

from tests.support.adapters import ARMS as MORE
from tests.support.adapters import BUILDERS, _graph, options_of
from tests.support.arm import arm, native_tools
from tests.support.planned import PlannedChat, PlannedChatModel, PlannedModel
from trellis import Harness, ReAct, Settings, ask_user, middleware, sandbox, tool
from trellis.contracts import RunStatus
from trellis.harness import trail
from trellis.harness.agui.sse import decode
from trellis.harness.files import scope
from trellis.harness.identity import conversation_key
from trellis.harness.journal import Journal
from trellis.harness.middleware import RunCheckpointer
from trellis.harness.sandbox.local import LocalFolders
from trellis.harness.tools.results import EVICTED, MAX_CHARS

ARMS: Final = {
    **BUILDERS,
    "react-deep": MORE["react-deep"],
    "openai-sandbox": MORE["openai-sandbox"],
}
#: each arm, the SDK's ``SandboxAgent`` marked ``host_execution`` (its shell runs here)
NAMES: Final = [
    pytest.param(n, marks=pytest.mark.host_execution) if n == "openai-sandbox" else n
    for n in sorted(ARMS)
]
#: a table past the harness's cut, and its last row
ROWS: Final = "sku,stock\n" + "".join(f"S{i:05d},{i}\n" for i in range(9_000))
LAST: Final = "S08999,8999"
#: the arms whose framework saves a large result itself: Deep Agents' (``ReAct`` is built on it)
SAVED_BY_FRAMEWORK: Final = {"react", "react-deep", "deepagents"}
#: Kimi Code: past its own limit it keeps the result itself, and its model reads its notice
CUT_BY_FRAMEWORK: Final = {"kimi"}
#: a query of a result, as a model told of one would make it
QUERY: Final = ("query_result", {"file_path": "/large_tool_results/x", "sql": "SELECT 1 AS one"})


@tool(side_effects="read")
def stock() -> str:
    """The stock list."""
    return ROWS


def told(model: Any) -> tuple[set[str], str]:
    """The tools ``model`` was offered in any request, and everything it was sent, as each test
    model records them — for Claude Code's CLI, what its record says it was started with."""
    if isinstance(model, Path):
        record = json.loads(model.read_text())
        return set(record["tools"]), json.dumps(record)
    if isinstance(model, PlannedModel):
        return {n for names in model.tools for n in names}, model.said()
    if isinstance(model, PlannedChatModel):
        return {n for r in model.requests for n in r["tools"]}, model.said()
    if isinstance(model, PlannedChat):
        bodies = model.requests
        return {t["function"]["name"] for b in bodies for t in b.get("tools") or ()}, model.said()
    return {n for names in model.offered() for n in names}, model.said()  # Kimi's endpoint


async def _kept(h: Harness, run_id: str) -> dict[str, str]:
    """The results run ``run_id`` kept for its model, as its journal saved them."""
    record = await h.runs.get(run_id, tenant=await h._tenant())
    assert record is not None
    journal = await Journal.read(record.checkpoint, h.runs.artifacts, tenant=record.tenant_id)
    refs = {*journal.stored, *journal.result_refs}  # stored by reference as the run saved
    return {**journal.results, **dict.fromkeys(refs, "stored")}


@pytest.mark.parametrize("name", NAMES)
async def test_a_large_result_reaches_the_framework_whole_and_no_reader_is_told(
    harness: Harness, tmp_path: Path, name: str
) -> None:
    """The run is without ``results``: nothing is kept for the model, no reader is offered or
    named, and the result reaches the framework whole — its own handling applies."""
    assert len(ROWS) > MAX_CHARS
    seen: list[Any] = []
    target, tools = await ARMS[name](harness, [stock], tmp_path, [("stock", {})], seen=seen)
    wrapped = harness.wrap(target, id=f"wr-{name}", framework_options=options_of(target))
    done = await arm(wrapped, tools).run(
        "how much stock?", user="ada", thread="t1", without={"results"}
    )
    assert done.status is RunStatus.SUCCESS, done.error
    assert await _kept(harness, done.run_id) == {}
    offered, said = told(seen[0]) if seen else (set(), "")
    answer = str(done.answer)
    assert "query_result" not in offered and "query_result" not in said + answer
    if name in SAVED_BY_FRAMEWORK:  # Deep Agents' own stub: its own read_file reads its file
        assert answer.startswith(f"Done. {EVICTED}") and LAST in answer, answer[:300]
    elif name in CUT_BY_FRAMEWORK:  # Kimi's own cut: its file, read with its own Read
        assert "read_file" not in offered and EVICTED not in answer, answer[:300]
        assert "the full output was saved to a file" in answer, answer[:300]
    else:  # the framework's model reads it whole
        assert "read_file" not in offered and "read_file" not in said, offered
        assert answer.rstrip().endswith(LAST) and "S00000" in answer, answer[-300:]
    if name == "claude_agent_sdk":  # Claude Code's own limit on an MCP result: its default
        assert json.loads(said)["max_mcp_output_tokens"] is None


#: what a run writes for its user with the harness's shell, and the choices its ask offers
WRITE: Final = "mkdir -p outputs && printf 'n\\n1\\n' > outputs/report.txt"
OPTIONS: Final = ["amber-7", "basalt-9"]
#: the arm with no model of its own: its code calls the tools, and nothing is offered
NO_MODEL: Final = "function"
#: the arms whose run keeps no large result in its journal today, with ``results`` on: the
#: function's code reads it whole, a graph built by hand binds no reader of the harness's, and
#: a Deep Agents graph and ``ReAct`` on Deep Agents' files save it in their files themselves
UNKEPT: Final = {NO_MODEL, "graph", "deepagents", "react-deep"}
#: the arms whose model is offered and told no reader today: no model, and a graph built by
#: hand that binds none
UNTOLD: Final = {NO_MODEL, "graph"}


@pytest.mark.parametrize("switch", ["on", "off"])
@pytest.mark.parametrize("name", NAMES)
async def test_a_run_with_tools_an_ask_and_a_file_works_with_and_without_results(
    tmp_path: Path, name: str, switch: str
) -> None:
    """The same run both ways — a large result read, the user asked, a file written in
    ``outputs/`` — on every arm: it asks once, ends with the answer it got, and the file reaches
    the user. Without ``results`` nothing is kept for the model and nothing offers or names
    ``query_result``; with it, as today, the large result is kept and ``query_result`` is
    offered or named."""
    without = {"results"} if switch == "on" else set()
    url = f"file://{tmp_path / 'files'}"
    async with Harness(config=Settings(files_url=url, host_execution="allow")) as h:
        folders = sandbox(LocalFolders(tmp_path / "runs"))
        ask = ("ask_user", {"question": "Which one?", "options": OPTIONS})
        plan = [("stock", {}), ask, ("sandbox_exec", {"command": WRITE})]
        seen: list[Any] = []
        sources = [stock, ask_user(), folders.tools()]
        target, tools = await ARMS[name](h, sources, tmp_path, plan, seen=seen)
        wrapped = h.wrap(target, id=f"wr-both-{name}", framework_options=options_of(target))
        agent = arm(wrapped, tools)
        paused = await agent.run("save the report", user="ada", thread="t1", without=without)
        assert paused.interrupt is not None, (paused.status, paused.error)
        assert paused.interrupt.question.startswith("Which one?"), paused.interrupt
        done = await agent.resume(
            paused.interrupt.interrupt_id, "answer", answer=OPTIONS[1], reviewer="ada"
        )
        assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
        chat = conversation_key("default", "ada", "t1")
        assert await h.files.read(scope("default", "ada", chat, done.run_id), "report.txt") == (
            b"n\n1\n"
        )
        kept = await _kept(h, done.run_id)
        offered, said = told(seen[0]) if name != NO_MODEL else (set(), "")
    named = "query_result" in offered or "query_result" in said
    if switch == "on":
        assert kept == {} and not named, (kept.keys(), offered)
    else:  # as today: kept by the run where the harness keeps it, the reader offered or named
        assert bool(kept) is (name not in UNKEPT), kept.keys()
        assert named is (name not in UNTOLD), offered


#: where Deep Agents saves the planned call's result, by arm: its path names the call's id
SAVED_AT: Final = {
    "react": "/large_tool_results/call_1",
    "react-deep": "/large_tool_results/call_1",
    "deepagents": "/large_tool_results/call_1_0",
}


@pytest.mark.parametrize("name", sorted(SAVED_AT))
async def test_deep_agents_reads_back_the_result_it_saved_with_its_own_read_file(
    harness: Harness, tmp_path: Path, name: str
) -> None:
    """A run without ``results`` on Deep Agents (``ReAct`` is built on it): its own
    ``read_file`` pages the result it saved — the harness answers none of its calls."""
    plan = [("stock", {}), ("read_file", {"file_path": SAVED_AT[name], "offset": 8990})]
    target, tools = await ARMS[name](harness, [stock], tmp_path, plan)
    agent = arm(harness.wrap(target, id=f"wr-read-{name}"), tools)
    done = await agent.run("how much stock?", user="ada", without={"results"})
    assert done.status is RunStatus.SUCCESS, done.error
    assert LAST.split(",")[0] in str(done.answer) and EVICTED not in str(done.answer), done.answer


async def test_without_results_per_agent_keeps_nothing_for_any_run(
    harness: Harness, tmp_path: Path
) -> None:
    """``h.wrap(without={"results"})``: every run of the agent is without it."""
    model = PlannedChatModel(plan=[("stock", {})])
    graph = create_agent(model, tools=await native_tools(harness, stock, framework="langgraph"))
    agent = arm(harness.wrap(graph, id="wr-agent", without={"results"}), [stock])
    done = await agent.run("how much stock?", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert await _kept(harness, done.run_id) == {}
    assert str(done.answer).rstrip().endswith(LAST)
    assert not {"read_file", "query_result"} & {n for r in model.requests for n in r["tools"]}


#: each arm, and what its framework says of a call of a tool its run does not offer — the
#: LangChain graphs' tool nodes, the OpenAI Agents SDK, Claude Code and Kimi Code their own;
#: a graph that binds the harness's readers (``h.harness_tools()``) the harness's refusal
REFUSING: Final = {
    "react": "query_result is not a valid tool",
    "react-deep": "query_result is not a valid tool",
    "middleware": "query_result is not a valid tool",
    "langgraph": "query_result is not a valid tool",
    "deepagents": "query_result is not a valid tool",
    "graph": "query_result is not a valid tool",
    "graph-readers": "no tool named 'query_result'",
    "middleware-readers": "no tool named 'query_result'",
    "openai_agents": "Tool 'query_result' not found",
    "openai-sandbox": "Tool 'query_result' not found",
    "claude_agent_sdk": "Tool 'query_result' not found",
    "kimi": 'Tool "mcp__trellis__query_result" not found',
}
REFUSED: Final = [
    pytest.param(n, marks=pytest.mark.host_execution) if n == "openai-sandbox" else n
    for n in sorted(REFUSING)
]


@pytest.mark.parametrize("name", REFUSED)
async def test_a_call_of_a_reader_is_refused_as_an_unoffered_tools(
    harness: Harness, tmp_path: Path, name: str
) -> None:
    """A model that calls ``query_result`` in a run without ``results`` is refused as for any
    tool its run does not offer: the query does not run."""
    plan, seen = [("stock", {}), QUERY], []
    if name == "graph-readers":  # bound as it is built, before a run says what it is without
        built = await _graph(harness, [stock], tmp_path, plan, seen=seen, harness_tools=True)
    elif name == "middleware-readers":  # bound too: its middleware offers per model call
        built = await _with_readers(harness, plan, seen)
    else:
        built = await ARMS[name](harness, [stock], tmp_path, plan, seen=seen)
    target, tools = built
    wrapped = harness.wrap(target, id=f"wr-refused-{name}", framework_options=options_of(target))
    done = await arm(wrapped, tools).run("how much stock?", user="ada", without={"results"})
    assert REFUSING[name] in str(done.answer), done.answer
    # a graph built by hand offers what it bound (as every part a run is without:
    # ``test_harness_tools_up_front.PER_RUN``); a call of it is refused all the same
    assert ("query_result" in told(seen[0])[0]) is (name == "graph-readers")
    if name.endswith("-readers"):  # the harness's refusal, recorded once
        record = await harness.runs.get(done.run_id, tenant=await harness._tenant())
        assert record is not None
        kept = await trail.read(harness.runs.artifacts, record)
        assert kept is not None
        (step,) = [s for s in kept["steps"] if s["tool"] == "query_result"]
        assert step["status"] == "error" and step["error_class"] == "ToolNotFoundError", step


async def _with_readers(h: Harness, plan: list[Any], seen: list[Any]) -> tuple[Any, list[Any]]:
    """``create_agent`` with ``trellis.middleware()``, given the harness's tools as they are
    built (``h.harness_tools()``: the readers among them)."""
    model = PlannedChatModel(plan=plan)
    seen.append(model)
    given = [*await native_tools(h, stock, framework="langgraph"), *await h.harness_tools()]
    unique = list({t.name: t for t in given}.values())
    graph = create_agent(
        model, tools=unique, middleware=middleware(), checkpointer=RunCheckpointer()
    )
    return graph, [stock]


class _Front:
    """A chat front end of user ``u1``, and its results routes."""

    def __init__(self, agent: Any) -> None:
        app = FastAPI()

        def user_of(request: Request) -> str:
            return request.headers.get("x-user", "")

        agent.serve_chat(app, path="/chat", identity=user_of)
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://a", headers={"x-user": "u1"}
        )

    async def get(self, route: str, **params: str) -> httpx.Response:
        return await self.http.get(f"/chat{route}", params=params)


async def test_the_results_routes_serve_a_run_without_results_by_its_call(
    harness: Harness,
) -> None:
    """A front end of a run without ``results`` pages the large result by the call its cut
    event names, as for any run: the whole result, and its table; a reference the run never
    kept is the routes' 404."""
    react = ReAct("You work.", PlannedChat([("stock", {})]), tools=[stock])
    front = _Front(harness.wrap(react, id="wr-ui", without={"results"}))
    body = {"threadId": "t1", "messages": [{"id": "q", "role": "user", "content": "stock?"}]}
    events = [e for _, e in decode((await front.http.post("/chat/run", json=body)).text)]
    assert events[-1]["type"] == "RUN_FINISHED", events[-1]
    run_id = events[-1]["runId"]
    (cut,) = [
        e
        for e in events
        if e["type"] == "TOOL_CALL_RESULT"
        and e.get("metadata", {}).get("trellis", {}).get("result")
    ]
    route = f"/runs/{run_id}/results/{cut['metadata']['trellis']['result']}"
    whole = await front.get(route, limit="1000000")
    assert whole.status_code == 200 and whole.json()["text"] == ROWS, whole.text[:300]
    tables = await front.get(f"{route}/tables")
    assert tables.status_code == 200, tables.text
    assert [t["rows"] for t in tables.json()["tables"]] == [9_000], tables.text
    missing = await front.get(f"/runs/{run_id}/results/{'0' * 32}/tables")
    assert missing.status_code == 404, missing.text
    await front.http.aclose()
