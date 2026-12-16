"""A three-level cascading selection through a UI tool's own payload and the calls route, on
every arm: ``render_ui`` shows dropdown 1 from a data reference to the regions' stored result
(``{"trellis/rows": {...}}`` in its arguments); each pick is ``POST {path}/runs/{run}/calls/
{render_ui's call}/actions/{tool}`` with the args, one governed call whose cut result the front
end pages by its handle (``metadata.trellis.result``) for the next dropdown. Nothing per case:
the agent's tools, and a front end driving the routes exactly as one would.

Each level's result is large enough to be kept (a data reference names only stored results).
A pick made while the run that rendered waits on the user (``ask_user``) reads that run's
results by its data references, and a run resumed on another Harness renders them again."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final, cast

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.adapters import ARMS, BUILDERS, options_of
from tests.support.arm import arm
from tests.support.planned import Reworded
from trellis import Harness, Hooks, Settings, tool
from trellis.harness.agui.sse import decode
from trellis.harness.journal import content_key
from trellis.harness.runs import LocalRuns
from trellis.harness.tools.bound import BOUND_ROWS, ROWS_KEY
from trellis.harness.tools.convert import text_of

PATH: Final = "/chat"
THREAD: Final = "cascade"
PAD: Final = "x" * 1800  # each row's detail: a few dozen rows make a result past the keep limit
REGIONS: Final = [f"R{n:02d}" for n in range(50)]

#: every call the cascade's tools ran, in order
RAN: list[tuple[str, Any]] = []


def stores_of(region: str) -> list[str]:
    return [f"{region}-S{n:02d}" for n in range(50)]


def styles_of(region: str, store: str) -> list[str]:
    return [f"{store}-Y{n:02d}" for n in range(50)]


@tool(side_effects="read")
def list_regions() -> dict[str, Any]:
    """Every region: the first level of the store picker."""
    RAN.append(("list_regions", {}))
    return {"regions": [{"region": r, "detail": PAD} for r in REGIONS]}


@tool(side_effects="read")
def list_stores(region: str) -> dict[str, Any]:
    """The stores of a region: the picker's second level.

    Args:
        region: the region picked.
    """
    RAN.append(("list_stores", {"region": region}))
    return {"stores": [{"store": s, "region": region, "detail": PAD} for s in stores_of(region)]}


@tool(side_effects="read")
def list_styles(region: str, store: str) -> dict[str, Any]:
    """The styles a store of a region carries: the picker's third level.

    Args:
        region: the region picked.
        store: the store picked.
    """
    RAN.append(("list_styles", {"region": region, "store": store}))
    return {"styles": [{"style": y, "store": store, "region": region, "detail": PAD}
                       for y in styles_of(region, store)]}  # fmt: skip


@tool(side_effects="read")
def render_ui(payload: dict[str, Any]) -> str:
    """Render the UI service's own payload; rows of a stored result as {"trellis/rows": {...}}.

    Args:
        payload: the payload.
    """
    RAN.append(("render_ui", payload))
    return "rendered"


@tool(side_effects="read")
def review_regions(regions: list[Any]) -> str:
    """Review the given regions.

    Args:
        regions: the regions' rows.
    """
    RAN.append(("review_regions", regions))
    return f"{len(regions)} regions reviewed"


@tool(side_effects="write")
def save_choice(region: str) -> str:
    """Save the region picked: asks first.

    Args:
        region: the region picked.
    """
    RAN.append(("save_choice", region))
    return f"{region} saved"


#: Released by a test while the run waits inside :func:`hold` (the run still working); set as a
#: run enters it — made anew by each test, in its own event loop.
HELD: list[asyncio.Event] = []
HOLDING: list[asyncio.Event] = []


@tool(side_effects="read")
async def hold() -> str:
    """Wait a moment: the run is still working meanwhile."""
    HOLDING[-1].set()
    await HELD[-1].wait()
    return "held"


TOOLS: Final = [
    list_regions,
    list_stores,
    list_styles,
    render_ui,
    review_regions,
    hold,
    save_choice,
]


class Decided(Hooks):
    """Every decision of the run's calls, in order."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, Any]]] = []

    async def before_tool(self, call: Any) -> Any:
        self.seen.append((call.tool, dict(call.args)))
        return None


#: the regions' content name: the ref where the harness keeps the result (a CLI's script is fixed
#: when it is built)
REGIONS_KEY: Final = content_key(
    "result", text_of({"regions": [{"region": r, "detail": PAD} for r in REGIONS]})
)


def regions_ref(ref: str, table: str = "regions") -> dict[str, Any]:
    return {ROWS_KEY: {"ref": ref, "table": table, "columns": ["region"], "limit": 200}}


class KeptRegions(Reworded):
    """``render_ui``'s arguments with the regions' stored ref the model was told: the run's
    kept result holding them, found when the call is made (its ref is the engine's: a content
    name, or the call's id where Deep Agents kept it)."""

    def worded(self) -> dict[str, Any]:
        from trellis import current
        from trellis.harness.tools import query, results

        runtime = current()
        kept = query.saved(runtime) if runtime is not None else {}
        path = next((p for p, text in kept.items() if '"regions"' in text[:40]), None)
        ref = results.ref_of(path) if path else REGIONS_KEY
        return {"payload": {"region": regions_ref(ref)}}


#: the ref the model is told where it is fixed: Deep Agents keeps the result under its call's id
#: (the stub's /large_tool_results/call_1_0); a CLI's script is fixed when it is built (the
#: content name)
FIXED: Final = {
    "deepagents": "call_1_0",
    "react-deep": "call_1",  # ReAct on Deep Agents' files: its saved file, by the call's id
    "claude_agent_sdk": REGIONS_KEY,
    "function": REGIONS_KEY,
}


def rendered(framework: str) -> Any:
    """The model's ``render_ui`` call's arguments on ``framework``."""
    fixed = FIXED.get(framework)
    return (
        KeptRegions({}, again={}) if fixed is None else {"payload": {"region": regions_ref(fixed)}}
    )


#: Why an arm does not run the cascade (each one checked: strict, so a fix shows).
NOT_YET: Final = {
    "function": "missing capability: a function target keeps no result, so render_ui's reference "
    "is refused: 'render_ui was not run: no stored result … in this run'",
}
FRAMEWORKS: Final = [
    pytest.param(f, marks=pytest.mark.xfail(strict=True, reason=NOT_YET[f])) if f in NOT_YET else f
    for f in BUILDERS
]


class Front:
    """A front end on one chat surface: a user, a thread, its requests."""

    def __init__(self, app: FastAPI, user: str = "u1") -> None:
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                      base_url="http://a", headers={"x-user": user})  # fmt: skip

    async def run(self, text: str) -> list[dict[str, Any]]:
        body = {"threadId": THREAD, "messages": [{"id": "m1", "role": "user", "content": text}]}
        return [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]

    async def pick(
        self, run_id: str, call: str, tool_name: str, args: dict[str, Any], user: str = "u1"
    ) -> httpx.Response:
        route = f"{PATH}/runs/{run_id}/calls/{call}/actions/{tool_name}"
        return await self.http.post(route, json={"args": args}, headers={"x-user": user})

    async def resume(self, interrupt: str, payload: Any) -> list[dict[str, Any]]:
        body = {"threadId": THREAD, "messages": [],
                "resume": [{"interruptId": interrupt, "payload": payload}]}  # fmt: skip
        return [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]


def served(agent: Any) -> FastAPI:
    app = FastAPI()

    def user_of(request: Request) -> str:
        return request.headers.get("x-user", "")

    agent.serve_chat(app, path=PATH, identity=user_of)
    return app


async def built(
    h: Harness, framework: str, tmp: Path, plan: list[Any], hooks: list[Any] | None = None
) -> Any:
    # a graph built by hand keeps results only with the harness's readers bound
    bound: dict[str, Any] = {"harness_tools": True} if framework == "graph" else {}
    target, tools = await ARMS[framework](h, list(TOOLS), tmp, list(plan), **bound)
    wrapped = h.wrap(target, id=f"calls-{framework}", hooks=hooks or [],
                     framework_options=options_of(target))  # fmt: skip
    return arm(wrapped, tools)


@pytest.fixture(autouse=True)
def fresh() -> None:
    RAN.clear()


@pytest.fixture
async def harness(tmp_path: Path) -> AsyncIterator[Harness]:
    async with Harness(
        config=Settings(files_url=(tmp_path / "files").as_uri()), runs=LocalRuns()
    ) as h:
        yield h


def calls_in(events: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Each call a stream made: its tool and the arguments it was made with."""
    names = {e["toolCallId"]: e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"}
    args: dict[str, str] = {}
    for e in events:
        if e["type"] == "TOOL_CALL_ARGS":
            args[e["toolCallId"]] = args.get(e["toolCallId"], "") + e["delta"]
    return [(n, json.loads(args.get(i) or "{}")) for i, n in names.items()]


def ok(response: httpx.Response) -> list[dict[str, Any]]:
    assert response.status_code == 200, response.text
    return [e for _, e in decode(response.text)]


def kept_page(events: list[dict[str, Any]], tool_name: str) -> str | None:
    """The handle on the cut result of the stream's ``tool_name`` call (its call id)."""
    names = {e["toolCallId"]: e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"}
    for e in events:
        if e["type"] == "TOOL_CALL_RESULT" and names.get(e["toolCallId"]) == tool_name:
            return ((e.get("metadata") or {}).get("trellis") or {}).get("result")
    return None


def ui_call(events: list[dict[str, Any]]) -> str:
    (call,) = [e["toolCallId"] for e in events if e.get("toolCallName") == "render_ui"]
    return str(call)


def shown_regions() -> list[str]:
    shown = [p for n, p in RAN if n == "render_ui"]
    assert shown, RAN
    return [r["region"] for r in shown[-1]["region"]]


@pytest.mark.parametrize("framework", FRAMEWORKS)
async def test_the_cascade_through_a_ui_tools_own_payload_and_the_calls_route(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """Dropdown 1 from a data reference; picks R00, then R07 and its third store's styles, then
    back to R00: each pick one governed call, decided once, its cut result paged by its handle
    in the pick's own run (a pick is a turn of its own). Another user's pick is not found."""
    decided = Decided()
    plan = [("list_regions", {}), ("render_ui", rendered(framework))]
    agent = await built(harness, framework, tmp_path, plan, [decided])
    front = Front(served(agent))
    first = await front.run("Pick a store")
    assert first[-1]["type"] == "RUN_FINISHED", first[-1]
    assert shown_regions() == REGIONS
    run_id, call = first[-1]["runId"], ui_call(first)

    async def picked(tool_name: str, args: dict[str, Any], table: str) -> list[dict[str, Any]]:
        """The pick's call, decided once, and the next dropdown's options: its cut result,
        paged by its handle in that pick's run."""
        before = len(decided.seen)
        events = ok(await front.pick(run_id, call, tool_name, args))
        assert calls_in(events) == [(tool_name, args)]
        assert decided.seen[before:] == [(tool_name, args)]
        handle = kept_page(events, tool_name)
        assert handle, events
        r = await front.http.get(f"{PATH}/runs/{events[-1]['runId']}/results/{handle}/tables/{table}",
                                 params={"rows": "objects", "limit": 200})  # fmt: skip
        assert r.status_code == 200, r.text
        return r.json()["rows"]

    stores = await picked("list_stores", {"region": "R00"}, "stores")
    assert [r["store"] for r in stores] == stores_of("R00")
    stores = await picked("list_stores", {"region": "R07"}, "stores")
    assert [r["store"] for r in stores] == stores_of("R07")
    styles = await picked("list_styles", {"region": "R07", "store": "R07-S03"}, "styles")
    assert [r["style"] for r in styles] == styles_of("R07", "R07-S03")
    stores = await picked("list_stores", {"region": "R00"}, "stores")  # back to the first choice
    assert [r["store"] for r in stores] == stores_of("R00")
    other = await front.pick(run_id, call, "list_stores", {"region": "R01"}, user="u2")
    assert other.status_code == 404


PICKS: Final = [(f, w) for f in ["react", "deepagents", "langgraph"] for w in [False, True]]


@pytest.mark.parametrize("elsewhere", [False, True])
@pytest.mark.parametrize(("framework", "waits"), PICKS)
async def test_a_pick_reads_the_rendering_runs_results_by_its_data_reference(
    harness: Harness, tmp_path: Path, framework: str, waits: bool, elsewhere: bool
) -> None:
    """A pick is a turn of its own: the data reference the front end read of ``render_ui``'s
    call (the ``bound_rows`` event) names the rendering run's stored result, and the pick's
    call is given its rows — after that run ended, or while it waits on the user
    (``ask_user``: ``conversation.waiting``), here or on another Harness sharing its stores."""
    asks = [("ask_user", {"question": "Which one?"})] if waits else []
    plan = [("list_regions", {}), ("render_ui", rendered(framework)), *asks]
    agent = await built(harness, framework, tmp_path, plan)
    first = await Front(served(agent)).run("Pick a store")
    assert first[-1]["outcome"]["type"] == ("interrupt" if waits else "success"), first[-1]
    (bound,) = [e["value"] for e in first if e.get("name") == BOUND_ROWS]
    (reference,) = bound["bind"].values()  # what the front end reads of render_ui's reference
    rows = {ROWS_KEY: {**reference, "where": [["region", "eq", "R07"]]}}
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        picker = await built(other, framework, tmp_path / "replica", plan) if elsewhere else agent
        response = await Front(served(picker)).pick(
            first[-1]["runId"], ui_call(first), "review_regions", {"regions": rows}
        )
    events = ok(response)
    assert events[-1]["outcome"]["type"] == "success", events[-1]
    assert RAN[-1] == ("review_regions", [{"region": "R07"}])


@pytest.mark.parametrize("elsewhere", [False, True])
@pytest.mark.parametrize("asks", ["ask_user", "approval", None])
async def test_a_pick_reads_a_waiting_deep_agents_result_its_own_thread_keeps(
    harness: Harness, tmp_path: Path, asks: str | None, elsewhere: bool
) -> None:
    """H36: a Deep Agent with a checkpointer of its own keeps the large result it saved
    (``call_1_0``) in its own thread's state, which the harness does not carry. The run waits on
    a question or an approval; a pick carrying a data reference to ``call_1_0`` is given its
    rows, as the tables route pages it, here and on another Harness sharing the stores — and
    after the run ended."""
    from langgraph.checkpoint.memory import InMemorySaver

    waits = {"ask_user": [("ask_user", {"question": "Which one?"})],
             "approval": [("save_choice", {"region": "R07"})]}.get(asks or "", [])  # fmt: skip
    plan = [("list_regions", {}), ("render_ui", rendered("deepagents")), *waits]

    def own() -> dict[str, Any]:  # a checkpointer of its own, each server's
        return {"checkpointer": InMemorySaver()}

    target, tools = await BUILDERS["deepagents"](harness, list(TOOLS), tmp_path, plan,
                                                 **own())  # fmt: skip
    agent = arm(harness.wrap(target, id="calls-deep-own"), tools)
    first = await Front(served(agent)).run("Pick a store")
    assert first[-1]["outcome"]["type"] == ("interrupt" if asks else "success"), first[-1]
    (bound,) = [e["value"] for e in first if e.get("name") == BOUND_ROWS]
    (reference,) = bound["bind"].values()
    assert reference["ref"] == "call_1_0"
    rows = {ROWS_KEY: {**reference, "where": [["region", "eq", "R07"]]}}
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        if elsewhere:
            again, more = await BUILDERS["deepagents"](
                other,
                list(TOOLS),
                tmp_path / "replica",
                plan,
                **own(),
            )
            picker = arm(other.wrap(again, id="calls-deep-own"), more)
        else:
            picker = agent
        front = Front(served(picker))
        page = await front.http.get(
            f"{PATH}/runs/{first[-1]['runId']}/results/call_1_0/tables/regions",
            params={"rows": "objects", "columns": "region", "limit": 200},
        )
        response = await front.pick(
            first[-1]["runId"], ui_call(first), "review_regions", {"regions": rows}
        )
    assert page.status_code == 200 and len(page.json()["rows"]) == len(REGIONS), page.text
    events = ok(response)
    assert events[-1]["outcome"]["type"] == "success", events[-1]
    assert RAN[-1] == ("review_regions", [{"region": "R07"}])


@pytest.mark.parametrize("framework", ["react", "langgraph"])
async def test_a_run_resumed_on_another_harness_renders_its_results_again(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """The run asks the user, and another Harness sharing its stores resumes it: ``render_ui``
    is given the rows of the result kept before the pause, by its data reference."""
    plan = [("list_regions", {}), ("ask_user", {"question": "Which one?"}),
            ("render_ui", rendered(framework))]  # fmt: skip
    agent = await built(harness, framework, tmp_path, plan)
    first = await Front(served(agent)).run("Pick a store")
    (asked,) = first[-1]["outcome"]["interrupts"]
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        replica = await built(other, framework, tmp_path / "replica", plan)
        resumed = await Front(served(replica)).resume(asked["id"], "R00")
    assert resumed[-1]["outcome"]["type"] == "success", resumed[-1]
    assert shown_regions() == REGIONS


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("history", [None, 1_000])
async def test_the_front_end_pages_the_rendered_result_by_its_data_reference(
    tmp_path: Path, framework: str, history: int | None
) -> None:
    """The ref the ``bound_rows`` event names is the one the tables route pages, after the run
    ended — the harness's name for a result it kept, or the framework's own where it kept the
    result itself (Deep Agents' files: ``call_1_0``) — also where the run's record keeps no
    copy of it (past ``TRELLIS_HISTORY_CHARS``)."""
    files = (tmp_path / "files").as_uri()
    budget: dict[str, Any] = {} if history is None else {"history_chars": history}
    async with Harness(config=Settings(files_url=files, **budget), runs=LocalRuns()) as h:
        plan = [("list_regions", {}), ("render_ui", rendered(framework))]
        agent = await built(h, framework, tmp_path, plan)
        front = Front(served(agent))
        await _paged(front)


async def _paged(front: Front) -> None:
    first = await front.run("Pick a store")
    assert first[-1]["type"] == "RUN_FINISHED", first[-1]
    (bound,) = [e["value"] for e in first if e.get("name") == BOUND_ROWS]
    (reference,) = bound["bind"].values()
    page = await front.http.get(
        f"{PATH}/runs/{first[-1]['runId']}/results/{reference['ref']}/tables/regions",
        params={"rows": "objects", "limit": 200, "columns": "region"},
    )
    assert page.status_code == 200, page.text
    assert [r["region"] for r in page.json()["rows"]] == REGIONS


async def test_a_graph_built_by_hand_without_the_harness_tools_is_told_to_bind_them(
    harness: Harness, tmp_path: Path
) -> None:
    """A graph built by hand that binds no ``h.harness_tools()`` keeps no large result (its
    model could not read a stub), so a data reference names none: the call is refused, naming
    the reference and how to make its results kept."""
    plan = [("list_regions", {}), ("render_ui", rendered("graph"))]
    target, tools = await BUILDERS["graph"](harness, list(TOOLS), tmp_path, list(plan))
    agent = arm(harness.wrap(target, id="calls-bare-graph"), tools)
    first = await Front(served(agent)).run("Pick a store")
    told = [e["content"] for e in first if e["type"] == "TOOL_CALL_RESULT"]
    assert f"no stored result {REGIONS_KEY} in this run" in told[-1], told
    assert "bind `await h.harness_tools()`" in told[-1], told
    assert not [n for n, _ in RAN if n == "render_ui"]


async def test_a_reference_in_a_list_is_filled_and_one_the_run_never_kept_is_refused(
    harness: Harness, tmp_path: Path
) -> None:
    """A data reference may stand as an element of a list (rows in its place there); one
    naming no result of a run that keeps others is refused naming it, with no word on binding
    the harness's tools."""
    plan = [("list_regions", {}), ("render_ui", {"payload": {"region": [regions_ref(REGIONS_KEY)]}}),
            ("render_ui", {"payload": {"region": regions_ref("nope")}})]  # fmt: skip
    agent = await built(harness, "react", tmp_path, plan)
    first = await Front(served(agent)).run("Pick a store")
    (shown,) = [p for n, p in RAN if n == "render_ui"]
    assert [r["region"] for r in shown["region"][0]] == REGIONS
    told = [e["content"] for e in first if e["type"] == "TOOL_CALL_RESULT"]
    assert "no stored result nope in this run." in told[-1] and "harness_tools" not in told[-1]


async def test_a_pick_while_the_waiting_turn_cannot_be_read_is_refused_and_said(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    """The run store cannot say which turn waits: the pick's reference names no result it
    reads, and the log says why (``pipeline._waited_on``)."""
    from trellis.harness import conversation

    plan = [("list_regions", {}), ("render_ui", rendered("react")),
            ("ask_user", {"question": "Which one?"})]  # fmt: skip
    agent = await built(harness, "react", tmp_path, plan)
    front = Front(served(agent))
    first = await front.run("Pick a store")
    (bound,) = [e["value"] for e in first if e.get("name") == BOUND_ROWS]
    (reference,) = bound["bind"].values()

    async def down(runtime: Any) -> Any:
        raise OSError("the run store is down")

    monkeypatch.setattr(conversation, "waiting", down)
    events = ok(await front.pick(first[-1]["runId"], ui_call(first), "review_regions",
                                 {"regions": {ROWS_KEY: reference}}))  # fmt: skip
    told = [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert f"no stored result {reference['ref']} in this run" in told[-1]
    assert "the results of the turn that waits were not read: OSError" in caplog.text


class _Asking:
    """What ``conversation.waiting`` reads of a turn: the user it is, its conversation."""

    def __init__(self, runs: LocalRuns) -> None:
        self.agent = type("A", (), {"harness": type("H", (), {"runs": runs})()})()
        self.agent_id, self.thread, self.user = "planner", "t1", "u1"
        self.tenant, self.run_id = "acme", "run_click"


@pytest.mark.parametrize(
    ("user_id", "metadata", "read"),
    [
        ("u1", {}, True),  # the user's own turn waits: its results are the click's to read
        (None, {"schedule_id": "s1"}, True),  # the user's schedule's fire: their turn too
        # no user's turn: started by another on the user's behalf, though the run store lists
        # it among the runs acting for them (``run_user``): never read by the user's click
        (None, {}, False),
    ],
)
async def test_only_the_users_own_turn_that_waits_is_read_by_their_click(
    user_id: str | None, metadata: dict[str, Any], read: bool
) -> None:
    from trellis.contracts import Interrupt, RunStart
    from trellis.harness import conversation

    runs = LocalRuns()
    start = RunStart(run_id="run_waits", tenant_id="acme", agent_id="planner", thread_id="t1",
                     user_id=user_id, on_behalf_of="u1", input="x", metadata=metadata)  # fmt: skip
    await runs.start(start)
    asked = Interrupt(tenant_id="acme", run_id="run_waits", question="Which one?")
    await runs.pause(asked, checkpoint={"journal": "theirs"})
    found = await conversation.waiting(cast(Any, _Asking(runs)))
    assert found == ({"journal": "theirs"} if read else None)


class KeptBySqlName(KeptRegions):
    """:class:`KeptRegions`, the table named by the SQL name the model was told (its tool's:
    ``list_regions``), not its outline's (``regions``)."""

    def worded(self) -> dict[str, Any]:
        ref = super().worded()["payload"]["region"][ROWS_KEY]["ref"]
        return {"payload": {"region": regions_ref(ref, table="list_regions")}}


def by_sql_name(framework: str) -> Any:
    """``render_ui``'s arguments by the SQL name (:class:`KeptBySqlName`)."""
    fixed = FIXED.get(framework)
    if fixed is None:
        return KeptBySqlName({}, again={})
    return {"payload": {"region": regions_ref(fixed, table="list_regions")}}


#: Why the tables route on another server cannot page a result while the run that keeps it
#: still works (strict: a fix shows).
WORKING_ELSEWHERE: Final = (
    "missing capability: a run's kept results reach the run store as it saves (a pause, its "
    "end), not as it keeps them, so another server finds none while it works: 'no result … of "
    "run …'"
)
WHEN: Final = [
    "ended-here", "ended-elsewhere", "waiting-here", "waiting-elsewhere", "working-here",
    pytest.param("working-elsewhere", marks=pytest.mark.xfail(strict=True, reason=WORKING_ELSEWHERE)),
]  # fmt: skip


@pytest.mark.parametrize("case", WHEN)
@pytest.mark.parametrize("framework", [f for f in FRAMEWORKS if f != "function"] + ["react-deep"])
async def test_the_name_a_binding_takes_is_the_one_the_tables_route_pages(
    harness: Harness, tmp_path: Path, framework: Any, case: str
) -> None:
    """H21/H37/H38: one name for a table, whatever reads it. A binding takes a table by the SQL
    name the model was told (``list_regions``); the tables route pages it by that name, and a
    click's data reference (the calls route) takes it too — for a result the harness kept and
    one its framework kept under a name of its own (Deep Agents' ``call_…``, ``ReAct`` on Deep
    Agents' files) — after the run ended, while it waits on a person (an approval), and while
    it is still working (inside a call; a click then waits its turn: paged only), here and on
    another Harness sharing the stores."""
    when, _, where = case.partition("-")
    elsewhere = where == "elsewhere"
    then = {"waiting": [("save_choice", {"region": "R07"})], "working": [("hold", {})]}
    plan = [("list_regions", {}), ("render_ui", by_sql_name(framework)), *then.get(when, [])]
    HELD.append(asyncio.Event())
    HOLDING.append(asyncio.Event())
    agent = await built(harness, framework, tmp_path, plan)
    front = Front(served(agent))
    running = asyncio.create_task(front.run("Pick a store"))
    first: list[dict[str, Any]] = []
    if when == "working":
        await asyncio.wait_for(HOLDING[-1].wait(), 30)
        (run_id,) = [s.run_id async for s in harness.runs.iterate(agent_id=f"calls-{framework}")]
    else:
        first = await running
        assert first[-1]["outcome"]["type"] == ("interrupt" if when == "waiting" else "success")
        run_id = first[-1]["runId"]
    assert shown_regions() == REGIONS
    ref = FIXED.get(framework, REGIONS_KEY)  # the ref render_ui's reference named
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        pager = Front(served(agent if not elsewhere else
                             await built(other, framework, tmp_path / "replica", plan)))  # fmt: skip
        page = await pager.http.get(
            f"{PATH}/runs/{run_id}/results/{ref}/tables/list_regions",
            params={"rows": "objects", "columns": "region", "limit": 200},
        )
        if when != "working":  # a click: the same ref, the same table name
            rows = {
                ROWS_KEY: {"ref": ref, "table": "list_regions", "where": [["region", "eq", "R07"]]}
            }
            clicked = await pager.pick(run_id, ui_call(first), "review_regions", {"regions": rows})
            told = [e.get("content") for e in ok(clicked) if e["type"] == "TOOL_CALL_RESULT"]
            assert RAN[-1][0] == "review_regions", told
            assert [r["region"] for r in RAN[-1][1]] == ["R07"], told
    HELD[-1].set()
    await running
    assert page.status_code == 200, page.text
    assert [r["region"] for r in page.json()["rows"]] == REGIONS


@pytest.mark.parametrize("elsewhere", [False, True])
@pytest.mark.parametrize("framework", [f for f in FRAMEWORKS if f != "function"] + ["react-deep"])
async def test_a_run_resumed_after_an_approval_binds_a_table_by_the_name_it_was_told(
    harness: Harness, tmp_path: Path, framework: Any, elsewhere: bool
) -> None:
    """H40: a run keeps a result (its table told by its tool's name, ``list_regions``), then
    waits on an approval before any data reference reads it; resumed — here, or on another
    Harness sharing the stores — its ``render_ui`` binds the table by that name, as it does
    with no wait. The name the run told is kept with the result as it is kept, not only once a
    reference read it (an attempt's tool names are its own: the resumed one had none)."""
    plan = [
        ("list_regions", {}),
        ("save_choice", {"region": "R07"}),
        ("render_ui", by_sql_name(framework)),
    ]
    agent = await built(harness, framework, tmp_path, plan)
    first = await Front(served(agent)).run("Pick a store")
    assert first[-1]["outcome"]["type"] == "interrupt", first[-1]
    (asked,) = first[-1]["outcome"]["interrupts"]
    files = (tmp_path / "files").as_uri()
    (tmp_path / "replica").mkdir()  # where another server's CLI keeps its session
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        resumer = await built(other, framework, tmp_path / "replica", plan) if elsewhere else agent
        done = await Front(served(resumer)).resume(asked["id"], True)
    told = [e.get("content") for e in done if e["type"] == "TOOL_CALL_RESULT"]
    assert done[-1]["outcome"]["type"] == "success", done[-1]
    assert ("save_choice", "R07") in RAN, RAN
    assert any(name == "render_ui" for name, _ in RAN), told
    assert shown_regions() == REGIONS, told


# --------------------------------------------------------------------------- a hand-built graph
async def graph_of(h: Harness, tmp: Path, plan: list[Any], hooks: list[Any]) -> Any:
    """The benchmark's hand-built graph (``benchmark/cost/complex.py``, kind ``graph``): the
    run's tools converted by the harness and bound only in its ``ToolNode`` beside
    ``h.harness_tools()``, none given to the harness as its own — and one LangChain tool of
    the graph's own (``native_note``), which the harness never made."""
    from langchain_core.tools import tool as lc_tool

    @lc_tool
    def native_note(region: str) -> str:
        """A note on a region, the graph's own."""
        RAN.append(("native_note", region))
        return f"{region} noted"

    shape: dict[str, Any] = {"harness_tools": True, "native": [native_note]}
    target, _ = await BUILDERS["graph"](h, list(TOOLS), tmp, plan, **shape)
    return arm(h.wrap(target, id="calls-graph-own", hooks=hooks), [])


class DeniedSave(Decided):
    """:class:`Decided`, denying ``save_choice`` of region ``R13``."""

    async def before_tool(self, call: Any) -> Any:
        from trellis import Deny

        await super().before_tool(call)
        args = dict(call.args)
        return (
            Deny("closed") if call.tool == "save_choice" and args.get("region") == "R13" else None
        )


@pytest.mark.parametrize("elsewhere", [False, True])
async def test_a_click_runs_a_tool_the_harness_made_for_a_hand_built_graphs_toolnode(
    harness: Harness, tmp_path: Path, elsewhere: bool
) -> None:
    """H23: a hand-built graph binds the run's tools, converted by the harness, in its
    ``ToolNode`` alone. A click names one: the harness tool inside the converted one runs
    through the bridge as any call — decided once, a write asks first and runs once approved,
    a denied one runs nothing, a data reference in its arguments filled — after the run
    ended, here and on another Harness sharing the stores; another user's click is 404."""
    decided = DeniedSave()
    plan = [("list_regions", {}), ("render_ui", rendered("graph"))]
    agent = await graph_of(harness, tmp_path, plan, [decided])
    first = await Front(served(agent)).run("Pick a store")
    assert shown_regions() == REGIONS, first[-1]
    run_id, call = first[-1]["runId"], ui_call(first)
    (bound,) = [e["value"] for e in first if e.get("name") == BOUND_ROWS]
    (reference,) = bound["bind"].values()
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        picker = (
            await graph_of(other, tmp_path / "replica", plan, [decided]) if elsewhere else agent
        )
        front = Front(served(picker))
        before = len(decided.seen)
        events = ok(await front.pick(run_id, call, "list_stores", {"region": "R07"}))
        assert calls_in(events) == [("list_stores", {"region": "R07"})]
        assert decided.seen[before:] == [("list_stores", {"region": "R07"})]  # decided once
        rows = {ROWS_KEY: {**reference, "where": [["region", "eq", "R07"]]}}
        events = ok(await front.pick(run_id, call, "review_regions", {"regions": rows}))
        assert RAN[-1] == ("review_regions", [{"region": "R07"}])
        paused = ok(await front.pick(run_id, call, "save_choice", {"region": "R07"}))
        (asked,) = paused[-1]["outcome"]["interrupts"]
        assert asked["reason"] == "approval" and ("save_choice", "R07") not in RAN
        await front.resume(asked["id"], True)
        assert [r for r in RAN if r[0] == "save_choice"] == [("save_choice", "R07")]
        denied = ok(await front.pick(run_id, call, "save_choice", {"region": "R13"}))
        assert denied[-1]["outcome"]["type"] == "success"
        assert ("save_choice", "R13") not in RAN
        other_user = await front.pick(run_id, call, "list_stores", {"region": "R01"}, user="u2")
        assert other_user.status_code == 404


async def test_a_tool_only_a_hand_built_toolnode_has_is_refused_at_once(
    harness: Harness, tmp_path: Path
) -> None:
    """A click naming a tool of the graph's own, which the harness never made, cannot be made
    by the harness: ``422`` at once, naming the tool and how to make it clickable; no run is
    opened."""
    plan = [("list_regions", {}), ("render_ui", rendered("graph"))]
    agent = await graph_of(harness, tmp_path, plan, [])
    front = Front(served(agent))
    first = await front.run("Pick a store")
    runs = [s async for s in harness.runs.iterate(agent_id="calls-graph-own")]
    refused = await front.pick(first[-1]["runId"], ui_call(first), "native_note", {"region": "R07"})
    assert refused.status_code == 422, refused.text
    assert "native_note" in refused.json()["detail"]
    assert "harness_tools" in refused.json()["detail"]
    assert [s async for s in harness.runs.iterate(agent_id="calls-graph-own")] == runs
    assert ("native_note", "R07") not in RAN
