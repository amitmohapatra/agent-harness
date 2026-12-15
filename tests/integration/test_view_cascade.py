"""A cascading selection declared only in a skill: a view template whose first dropdown's options
are tool A's result; the user's pick is an action that calls tool B with that value, and the
view is made again with dropdown 2 filled from B's newest result; the pick there calls tool C
with both choices, and a table fills from C's. Nothing per case: the skill's ``SKILL.md``, its
``views/cascade.json`` (sources, actions on nodes) and the agent's tools. A front end drives it
exactly as one would: ``POST {path}/runs/{run}/views/{view_id}/actions/{name}`` with the event
(``{"value": <picked>, ...}``), reading the view again from the ``ACTIVITY_SNAPSHOT``.

The same cascade through a UI tool's own payload (the ``render_ui`` way): data references in its
arguments, each pick ``POST {path}/runs/{run}/calls/{call_id}/actions/{tool}`` with the args.

Each level's result is large enough to be kept (a source names only stored results); one small
result (under the keep limit, fewer rows than a kept table) is shown to be no source."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI, Request

from tests.support.adapters import BUILDERS, options_of
from tests.support.arm import arm, declaring
from tests.support.planned import Reworded
from trellis import Deny, Harness, Hooks, Settings, tool
from trellis import skills as sk
from trellis.harness.agui.sse import decode
from trellis.harness.governance.catalog import Rule
from trellis.harness.journal import content_key
from trellis.harness.runs import LocalRuns
from trellis.harness.tools.convert import text_of

PATH: Final = "/chat"
THREAD: Final = "cascade"
SKILL: Final = "store-picker"
VIEW: Final = "cascade"
PAD: Final = "x" * 1800  # each row's detail: a few dozen rows make a result past the keep limit
REGIONS: Final = [f"R{n:02d}" for n in range(50)]

#: every call the cascade's tools ran, in order
RAN: list[tuple[str, dict[str, Any]]] = []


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
def store_note(region: str, store: str) -> dict[str, Any]:
    """A short note on a store (a small result: never kept).

    Args:
        region: the region picked.
        store: the store picked.
    """
    RAN.append(("store_note", {"region": region, "store": store}))
    return {"notes": [{"store": store, "note": "open"}]}


TOOLS: Final = [list_regions, list_stores, list_styles, store_note]

#: The skill: its text, and the view template that declares the cascade.
SKILL_MD: Final = f"""---
name: {SKILL}
description: Pick a region, then a store, then see its styles.
---
Call list_regions, list_stores with the first region, and list_styles with its first store;
then show `{SKILL}/views/{VIEW}.json` (results: []). The user's picks call the tools again.
"""
TEMPLATE: Final = {
    "view_id": VIEW,
    "sources": {
        "regions": {"tool": "list_regions"},
        "stores": {"tool": "list_stores"},
        "styles": {"tool": "list_styles"},
    },
    "component": "Form",
    "props": {
        "region": "{{ sql: SELECT region FROM stores LIMIT 1 }}",
        "store": "{{ sql: SELECT store FROM styles LIMIT 1 }}",
    },
    "children": [
        {
            "component": "Dropdown",
            "props": {"name": "region"},
            "bind": {"options": {"ref": "regions", "table": "regions", "columns": ["region"],
                                 "limit": 200, "rows": "objects"}},
            "actions": {"pick_region": {"tool": "list_stores", "args": {"region": "{{value}}"}}},
        },
        {
            "component": "Dropdown",
            "props": {"name": "store"},
            "bind": {"options": {"ref": "stores", "table": "stores", "columns": ["store", "region"],
                                 "limit": 200, "rows": "objects"}},
            "actions": {"pick_store": {"tool": "list_styles",
                                       "args": {"region": "{{region}}", "store": "{{value}}"}}},
        },
        {
            "component": "Table",
            "bind": {"rows": {"ref": "styles", "table": "styles",
                              "columns": ["style", "store", "region"], "rows": "objects"}},
        },
    ],
}  # fmt: skip
#: The cascade with its later levels optional: shown before they are called, empty.
OPTIONAL: Final = {
    **TEMPLATE,
    "sources": {
        "regions": {"tool": "list_regions"},
        "stores": {"tool": "list_stores", "optional": True},
        "styles": {"tool": "list_styles", "optional": True},
    },
}
PLAN: Final = [
    ("list_regions", {}),
    ("list_stores", {"region": "R00"}),
    ("list_styles", {"region": "R00", "store": "R00-S00"}),
    ("show", {"template": f"{SKILL}/views/{VIEW}.json", "results": []}),
]


def skill_source(tmp: Path, template: Any = TEMPLATE, md: str = SKILL_MD) -> Any:
    folder = tmp / "skills" / SKILL
    (folder / "views").mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(md)
    (folder / "views" / f"{VIEW}.json").write_text(json.dumps(template))
    return sk.directory(tmp / "skills")


class Decided(Hooks):
    """Every decision of the run's calls; denies ``list_stores`` of region ``denied``."""

    def __init__(self, denied: str | None = None) -> None:
        self.seen: list[tuple[str, dict[str, Any]]] = []
        self.denied = denied

    async def before_tool(self, call: Any) -> Any:
        self.seen.append((call.tool, dict(call.args)))
        if self.denied and call.tool == "list_stores" and call.args.get("region") == self.denied:
            return Deny("that region is closed to you")
        return None


def views(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("activityType") == "trellis.view"]


def options(view: dict[str, Any], level: int, key: str) -> list[str]:
    """The options a level of the view shows: its binding's rows, by ``key``."""
    node = view["content"]["children"][level]
    page = next(iter((node.get("data") or {}).values()), {})
    return [row[key] for row in page.get("rows", [])]


class Front:
    """A front end on one chat surface: a user, a thread, its requests."""

    def __init__(self, app: FastAPI, user: str = "u1") -> None:
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                      base_url="http://a", headers={"x-user": user})  # fmt: skip

    async def run(self, text: str) -> list[dict[str, Any]]:
        body = {"threadId": THREAD, "messages": [{"id": "m1", "role": "user", "content": text}]}
        return [e for _, e in decode((await self.http.post(f"{PATH}/run", json=body)).text)]

    async def pick(
        self, run_id: str, name: str, event: dict[str, Any], **kw: Any
    ) -> httpx.Response:
        route = f"{PATH}/runs/{run_id}/views/{VIEW}/actions/{name}"
        return await self.http.post(route, json={"event": event}, **kw)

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
    h: Harness,
    framework: str,
    tmp: Path,
    hooks: list[Any],
    *,
    plan: list[Any] = PLAN,
    src: Any = None,
) -> Any:
    target, tools = await BUILDERS[framework](h, list(TOOLS), tmp, list(plan),
                                              skills=src or skill_source(tmp))  # fmt: skip
    wrapped = h.wrap(target, id=f"cascade-{framework}", hooks=hooks,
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


#: Why an arm does not run the cascade (each one checked: strict, so a fix shows).
NOT_YET: Final = {
    "graph": "missing capability: a graph built by hand binds h.harness_tools(), which holds no "
    "show, so the plan's show is no tool of the graph and no view is sent",
}
FRAMEWORKS: Final = [
    pytest.param(f, marks=pytest.mark.xfail(strict=True, reason=NOT_YET[f])) if f in NOT_YET else f
    for f in BUILDERS
]
SHOWING: Final = [f for f in BUILDERS if f not in NOT_YET]


def calls_in(events: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Each call an action's stream made: its tool and the arguments it was made with."""
    names = {e["toolCallId"]: e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"}
    args: dict[str, str] = {}
    for e in events:
        if e["type"] == "TOOL_CALL_ARGS":
            args[e["toolCallId"]] = args.get(e["toolCallId"], "") + e["delta"]
    return [(n, json.loads(args.get(i) or "{}")) for i, n in names.items()]


def ok(response: httpx.Response) -> list[dict[str, Any]]:
    assert response.status_code == 200, response.text
    return [e for _, e in decode(response.text)]


@pytest.mark.parametrize("framework", FRAMEWORKS)
async def test_a_three_level_cascade_from_a_skill_template(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    decided = Decided()
    agent = await built(harness, framework, tmp_path, [decided])
    front = Front(served(agent))
    first = await front.run("Pick a store")
    assert first[-1]["type"] == "RUN_FINISHED", first[-1]
    (shown,) = views(first)
    run_id = first[-1]["runId"]
    assert shown["messageId"] == VIEW
    assert options(shown, 0, "region") == REGIONS
    assert options(shown, 1, "store") == stores_of("R00")
    # level 1: one governed call of list_stores with the picked region, the view made again
    before = len(decided.seen)
    events = ok(await front.pick(run_id, "pick_region", {"value": "R07"}))
    assert calls_in(events) == [("list_stores", {"region": "R07"})]
    assert decided.seen[before:] == [("list_stores", {"region": "R07"})]
    (again,) = views(events)
    assert again["messageId"] == VIEW
    assert options(again, 0, "region") == REGIONS  # the earlier level stays
    assert options(again, 1, "store") == stores_of("R07")  # the newest call's
    assert again["content"]["props"]["region"] == "R07"
    # level 2: list_styles with both choices
    before = len(decided.seen)
    events = ok(await front.pick(run_id, "pick_store", {"value": "R07-S03", "region": "R07"}))
    assert calls_in(events) == [("list_styles", {"region": "R07", "store": "R07-S03"})]
    assert decided.seen[before:] == [("list_styles", {"region": "R07", "store": "R07-S03"})]
    (again,) = views(events)
    assert options(again, 2, "style") == styles_of("R07", "R07-S03")
    assert options(again, 1, "store") == stores_of("R07")
    assert again["content"]["props"]["store"] == "R07-S03"
    # a changed level-1 choice replaces level 2's options
    events = ok(await front.pick(run_id, "pick_region", {"value": "R11"}))
    (again,) = views(events)
    assert options(again, 1, "store") == stores_of("R11")
    # back to the first choice: its options again, though its result is one kept before
    events = ok(await front.pick(run_id, "pick_region", {"value": "R00"}))
    (again,) = views(events)
    assert options(again, 1, "store") == stores_of("R00")
    # another user
    other = Front(served(agent), user="u2")
    refused = await other.pick(run_id, "pick_region", {"value": "R01"})
    assert refused.status_code == 404


async def shown_run(front: Front) -> tuple[str, dict[str, Any]]:
    first = await front.run("Pick a store")
    assert first[-1]["type"] == "RUN_FINISHED", first[-1]
    (shown,) = views(first)
    return first[-1]["runId"], shown


@pytest.mark.parametrize("framework", SHOWING)
async def test_a_denied_pick_runs_nothing_and_an_approved_one_runs_after_its_approval(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """A policy's denial (a before_tool hook) and an approval the catalog asks for
    (``approve_when``) on the pick's call: one decision each, nothing run unasked."""
    declaring(harness, list_stores=Rule(risk="read", approve_when='region == "R21"'))
    decided = Decided(denied="R13")
    agent = await built(harness, framework, tmp_path, [decided])
    front = Front(served(agent))
    run_id, _ = await shown_run(front)
    before = len(decided.seen)
    events = ok(await front.pick(run_id, "pick_region", {"value": "R13"}))
    assert decided.seen[before:] == [("list_stores", {"region": "R13"})]
    assert ("list_stores", {"region": "R13"}) not in RAN
    said = [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert said and "that region is closed to you" in said[0]
    assert not views(events)  # nothing changed: the view is not made again
    # an approval first, then the call, then the view
    paused = ok(await front.pick(run_id, "pick_region", {"value": "R21"}))
    assert paused[-1]["outcome"]["type"] == "interrupt", paused[-1]
    (asked,) = paused[-1]["outcome"]["interrupts"]
    assert asked["reason"] == "approval"
    assert ("list_stores", {"region": "R21"}) not in RAN
    done = await front.resume(asked["id"], True)
    assert RAN.count(("list_stores", {"region": "R21"})) == 1
    (again,) = views(done)
    assert options(again, 1, "store") == stores_of("R21")


@pytest.mark.parametrize("framework", SHOWING)
async def test_the_cascade_goes_on_after_the_run_ended_on_another_harness_sharing_its_stores(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """The run that showed the view has ended; a second Harness (another replica: the same run
    store and file store) serves the pick."""
    agent = await built(harness, framework, tmp_path, [Decided()])
    run_id, _ = await shown_run(Front(served(agent)))
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        replica = await built(other, framework, tmp_path / "replica", [Decided()])
        front = Front(served(replica))
        events = ok(await front.pick(run_id, "pick_region", {"value": "R07"}))
        assert calls_in(events) == [("list_stores", {"region": "R07"})]
        (again,) = views(events)
        assert options(again, 1, "store") == stores_of("R07")
        events = ok(await front.pick(run_id, "pick_store", {"value": "R07-S03", "region": "R07"}))
        (again,) = views(events)
        assert options(again, 2, "style") == styles_of("R07", "R07-S03")
        # back to the first choice there: its options again
        events = ok(await front.pick(run_id, "pick_region", {"value": "R00"}))
        (again,) = views(events)
        assert options(again, 1, "store") == stores_of("R00")
        refused = await Front(served(replica), user="u2").pick(
            run_id, "pick_region", {"value": "R01"}
        )
        assert refused.status_code == 404


@pytest.mark.parametrize("framework", SHOWING)
async def test_a_small_result_is_a_source(harness: Harness, tmp_path: Path, framework: str) -> None:
    """A result under the keep limit with fewer rows than a kept table is a view source too
    (``results.keep_source``): the view reads it; the model read it whole, as without a
    template, and no query names it."""
    template = {
        **TEMPLATE,
        "sources": {**TEMPLATE["sources"], "notes": {"tool": "store_note"}},
        "props": {**TEMPLATE["props"], "note": "{{ sql: SELECT note FROM notes LIMIT 1 }}"},
    }
    plan = [*PLAN[:3], ("store_note", {"region": "R00", "store": "R00-S00"}), PLAN[3]]
    agent = await built(
        harness, framework, tmp_path, [Decided()], plan=plan, src=skill_source(tmp_path, template)
    )
    first = await Front(served(agent)).run("Pick a store")
    (shown,) = views(first)
    assert shown["content"]["props"]["note"] == "open"
    said = [e["content"] for e in first if e["type"] == "TOOL_CALL_RESULT"]
    assert '{"notes": [{"store": "R00-S00", "note": "open"}]}' in said, said


@tool(side_effects="read")
def sized(rows: int) -> dict[str, Any]:
    """Some items.

    Args:
        rows: how many.
    """
    return {"items": [{"n": n, "pad": PAD} for n in range(rows)]}


async def _read_by_model(tmp: Path, framework: str, sources: dict[str, Any]) -> tuple[str, Any]:
    """What the model read in a run calling sized(1), then sized(40) (past the keep limit),
    with a template whose sources are ``sources``; and the run's journal past its end."""
    from trellis.harness.journal import Journal

    seen: list[Any] = []
    plan = [("sized", {"rows": 1}), ("sized", {"rows": 40})]
    src = skill_source(tmp, {**TEMPLATE, "sources": sources})
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        target, tools = await BUILDERS[framework](
            h, [*TOOLS, sized], tmp, plan, skills=src, seen=seen
        )
        agent = arm(h.wrap(target, id=f"reads-{framework}"), tools)
        done = await agent.run("go", user="u1", thread="t-reads")
        record = await h.runs.get(done.run_id)
        assert record is not None and record.checkpoint
        journal = await Journal.read(record.checkpoint, h.runs.artifacts, tenant=record.tenant_id)
    return "\n".join(m.said() for m in seen), journal


@pytest.mark.parametrize("framework", ["react", "langgraph", "middleware", "deepagents"])
async def test_a_source_kept_small_changes_nothing_the_model_reads(
    tmp_path: Path, framework: str
) -> None:
    """The model reads the same with a template naming the tool and without (the later large
    result's stub names its table as before), and only a template's source tool keeps a
    small result — flagged, one reference."""
    without, plain = await _read_by_model(tmp_path / "a", framework, TEMPLATE["sources"])
    within, kept = await _read_by_model(
        tmp_path / "b", framework, {**TEMPLATE["sources"], "items": {"tool": "sized"}}
    )
    assert within == without
    assert not any(r.source_only for r in plain.result_refs.values())
    flagged = [r for r in kept.result_refs.values() if r.source_only]
    assert [(r.tool, r.args) for r in flagged] == [("sized", {"rows": 1})]


# --------------------------------------------------------------------------- the render_ui way
ROWS_KEY: Final = "trellis/rows"


@tool(side_effects="read")
def render_ui(payload: dict[str, Any]) -> str:
    """Render the UI service's own payload; rows of a stored result as {"trellis/rows": {...}}.

    Args:
        payload: the payload.
    """
    RAN.append(("render_ui", payload))
    return "rendered"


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
        return {
            "payload": {
                "region": {
                    ROWS_KEY: {"ref": ref, "table": "regions", "columns": ["region"], "limit": 200}
                }
            }
        }


#: the regions' content name: the ref where the harness keeps the result (a CLI's script is fixed
#: when it is built)
REGIONS_KEY: Final = content_key(
    "result", text_of({"regions": [{"region": r, "detail": PAD} for r in REGIONS]})
)

CALLS_NOT_YET: Final = {
    "function": "missing capability: a function target keeps no result, so render_ui's reference "
    "is refused: 'render_ui was not run: no stored result … in this run'",
    "graph": "missing capability: a graph built by hand keeps no result (its model is given it "
    "whole: docs/tools.md), so render_ui's reference is refused: 'render_ui was not run: no "
    "stored result … in this run'",
}
CALL_FRAMEWORKS: Final = [
    pytest.param(f, marks=pytest.mark.xfail(strict=True, reason=CALLS_NOT_YET[f]))
    if f in CALLS_NOT_YET
    else f
    for f in BUILDERS
]


def kept_page(events: list[dict[str, Any]], tool_name: str) -> str | None:
    """The handle on the cut result of the stream's ``tool_name`` call (its call id)."""
    names = {e["toolCallId"]: e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"}
    for e in events:
        if e["type"] == "TOOL_CALL_RESULT" and names.get(e["toolCallId"]) == tool_name:
            return ((e.get("metadata") or {}).get("trellis") or {}).get("result")
    return None


@pytest.mark.parametrize("framework", CALL_FRAMEWORKS)
async def test_the_cascade_through_a_ui_tools_own_payload_and_the_calls_route(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """``render_ui`` shows dropdown 1 from a data reference; each pick is ``POST …/calls/
    {render_ui's call}/actions/{tool}`` with the args, one governed call whose cut result the
    front end pages by its handle (``metadata.trellis.result``) for the next dropdown."""
    # the ref the model is told: Deep Agents keeps the result under its call's id (the stub's
    # /large_tool_results/call_1_0); a CLI's script is fixed when it is built (the content name)
    fixed = {
        "deepagents": "call_1_0",
        "claude_agent_sdk": REGIONS_KEY,
        "function": REGIONS_KEY,
    }.get(framework)
    plan = [("list_regions", {}),
            ("render_ui", KeptRegions({}, again={}) if fixed is None else
             {"payload": {"region": {ROWS_KEY: {"ref": fixed, "table": "regions",
                                                "columns": ["region"], "limit": 200}}}})]  # fmt: skip
    decided = Decided()
    target, tools = await BUILDERS[framework](harness, [*TOOLS, render_ui], tmp_path, plan)
    agent = arm(harness.wrap(target, id=f"calls-{framework}", hooks=[decided],
                             framework_options=options_of(target)), tools)  # fmt: skip
    front = Front(served(agent))
    first = await front.run("Pick a store")
    assert first[-1]["type"] == "RUN_FINISHED", first[-1]
    shown = [p for n, p in RAN if n == "render_ui"]
    assert shown and [r["region"] for r in shown[-1]["region"]] == REGIONS
    run_id = first[-1]["runId"]
    (call,) = [e["toolCallId"] for e in first if e.get("toolCallName") == "render_ui"]

    async def pick(tool_name: str, args: dict[str, Any], user: str = "u1") -> httpx.Response:
        route = f"{PATH}/runs/{run_id}/calls/{call}/actions/{tool_name}"
        return await front.http.post(route, json={"args": args}, headers={"x-user": user})

    async def page(
        events: list[dict[str, Any]], tool_name: str, table: str
    ) -> list[dict[str, Any]]:
        """The next dropdown's options: the action turn's cut result, paged by its handle in
        that turn's run (the action is a turn of its own)."""
        handle = kept_page(events, tool_name)
        assert handle, events
        r = await front.http.get(f"{PATH}/runs/{events[-1]['runId']}/results/{handle}/tables/{table}",
                                 params={"rows": "objects", "limit": 200})  # fmt: skip
        assert r.status_code == 200, r.text
        return r.json()["rows"]

    before = len(decided.seen)
    events = ok(await pick("list_stores", {"region": "R07"}))
    assert calls_in(events) == [("list_stores", {"region": "R07"})]
    assert decided.seen[before:] == [("list_stores", {"region": "R07"})]
    assert [r["store"] for r in await page(events, "list_stores", "stores")] == stores_of("R07")
    events = ok(await pick("list_styles", {"region": "R07", "store": "R07-S03"}))
    assert calls_in(events) == [("list_styles", {"region": "R07", "store": "R07-S03"})]
    assert [r["style"] for r in await page(events, "list_styles", "styles")] == styles_of(
        "R07", "R07-S03"
    )
    events = ok(await pick("list_stores", {"region": "R11"}))
    assert [r["store"] for r in await page(events, "list_stores", "stores")] == stores_of("R11")
    events = ok(await pick("list_stores", {"region": "R00"}))  # back to the first choice
    assert [r["store"] for r in await page(events, "list_stores", "stores")] == stores_of("R00")
    assert (await pick("list_stores", {"region": "R01"}, user="u2")).status_code == 404


async def test_the_first_view_shows_level_one_alone(harness: Harness, tmp_path: Path) -> None:
    """Only list_regions called before show: the later levels' sources are optional, so the
    view shows dropdown 1 and the later levels empty (their SQL null) until the user picks."""
    plan = [PLAN[0], PLAN[3]]
    md = SKILL_MD.replace(
        "Call list_regions, list_stores with the first region, and list_styles with its first "
        "store;\nthen show",
        "Call list_regions, then show",
    )
    agent = await built(harness, "react", tmp_path, [Decided()], plan=plan,
                        src=skill_source(tmp_path, OPTIONAL, md))  # fmt: skip
    first = await Front(served(agent)).run("Pick a store")
    (shown,) = views(first)
    assert options(shown, 0, "region") == REGIONS
    assert options(shown, 1, "store") == [] and options(shown, 2, "style") == []
    assert shown["content"]["props"]["region"] is None


@pytest.mark.parametrize(
    ("sources", "said"),
    [
        ({"stores": {"tool": "list_stores"}}, "source stores: no stored result of list_stores"),
        (
            {"stores": {"tool": "list_storez", "optional": True}},
            "source stores: no tool list_storez in this run",
        ),
    ],
)
async def test_a_source_not_called_yet_fails_unless_optional_and_named_right(
    harness: Harness, tmp_path: Path, sources: dict[str, Any], said: str
) -> None:
    """A source not declared optional still fails as before; an optional one naming no tool of
    the run (a misspelling) fails too, naming it."""
    template = {**OPTIONAL, "sources": {**OPTIONAL["sources"], **sources}}
    agent = await built(harness, "react", tmp_path, [Decided()], plan=[PLAN[0], PLAN[3]],
                        src=skill_source(tmp_path, template))  # fmt: skip
    first = await Front(served(agent)).run("Pick a store")
    told = [e["content"] for e in first if e["type"] == "TOOL_CALL_RESULT"]
    assert not views(first) and said in told[-1], told[-1]


SHAPES: Final = {"empty_list": [], "empty_object": {}, "none": None, "values": ["a", "b"]}


@tool(side_effects="read")
def shaped(kind: str) -> Any:
    """A small result of a given shape.

    Args:
        kind: which shape.
    """
    return "plain words, no table" if kind == "text" else SHAPES[kind]


@pytest.mark.parametrize(
    ("kind", "first", "shown"),
    [
        ("empty_list", None, False),
        ("empty_object", None, False),
        ("none", None, False),
        ("values", "a", True),
    ],
)
async def test_a_tiny_result_is_a_source_of_no_rows_or_one_column(
    harness: Harness, tmp_path: Path, kind: str, first: Any, shown: bool
) -> None:
    """[], {} and null are a source of no rows (its SQL null, a node whose ``when`` reads it
    not shown); a list of plain values a table of one column, ``value``."""
    template = {
        "view_id": VIEW,
        "sources": {"items": {"tool": "shaped"}},
        "component": "Form",
        "props": {"first": "{{ sql: SELECT * FROM items LIMIT 1 }}"},
        "children": [{"component": "Card", "when": "SELECT 1 FROM items LIMIT 1", "props": {}}],
    }
    plan = [("shaped", {"kind": kind}), PLAN[3]]
    target, tools = await BUILDERS["react"](harness, [*TOOLS, shaped], tmp_path, plan,
                                            skills=skill_source(tmp_path, template))  # fmt: skip
    agent = arm(harness.wrap(target, id="tiny"), tools)
    events = await Front(served(agent)).run("go")
    told = [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    (view,) = views(events) or [{"content": {"props": {"first": told}}}]
    assert view["content"]["props"]["first"] == first
    assert bool(view["content"].get("children")) is shown


async def test_a_text_result_is_no_source_naming_its_tool(harness: Harness, tmp_path: Path) -> None:
    template = {"view_id": VIEW, "sources": {"items": {"tool": "shaped"}}, "component": "Form",
                "props": {"first": "{{ sql: SELECT * FROM items LIMIT 1 }}"}}  # fmt: skip
    plan = [("shaped", {"kind": "text"}), PLAN[3]]
    target, tools = await BUILDERS["react"](harness, [*TOOLS, shaped], tmp_path, plan,
                                            skills=skill_source(tmp_path, template))  # fmt: skip
    agent = arm(harness.wrap(target, id="text"), tools)
    first = await Front(served(agent)).run("go")
    told = [e["content"] for e in first if e["type"] == "TOOL_CALL_RESULT"]
    assert not views(first) and "source items: shaped's result is no table" in told[-1], told[-1]


NOTED: Final = {
    **TEMPLATE,
    "sources": {**TEMPLATE["sources"], "notes": {"tool": "store_note"}},
    "props": {**TEMPLATE["props"], "note": "{{ sql: SELECT note FROM notes LIMIT 1 }}"},
}


@pytest.mark.parametrize("framework", ["react", "deepagents"])
async def test_a_small_source_is_read_by_a_pick_on_another_harness_after_the_run_ended(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """The run that showed the view has ended; a pick served by another Harness sharing the
    stores finds the small source as it finds the large ones."""
    plan = [*PLAN[:3], ("store_note", {"region": "R00", "store": "R00-S00"}), PLAN[3]]
    agent = await built(harness, framework, tmp_path, [Decided()], plan=plan,
                        src=skill_source(tmp_path, NOTED))  # fmt: skip
    first = await Front(served(agent)).run("Pick a store")
    run_id = first[-1]["runId"]
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        replica = await built(other, framework, tmp_path / "replica", [Decided()], plan=plan,
                              src=skill_source(tmp_path / "replica", NOTED))  # fmt: skip
        events = ok(await Front(served(replica)).pick(run_id, "pick_region", {"value": "R11"}))
        (again,) = views(events)
        assert again["content"]["props"]["note"] == "open"
        assert options(again, 1, "store") == stores_of("R11")


@pytest.mark.parametrize("framework", ["react", "deepagents", "langgraph"])
async def test_a_pick_while_the_run_waits_finds_its_sources(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """A pick made while the run that showed the view waits on the user (ask_user) is a turn
    of its own: it reads the waiting turn's results — large and small, with their calls — as
    an ended turn's are handed on (``conversation.waiting``)."""
    plan = [*PLAN[:3], ("store_note", {"region": "R00", "store": "R00-S00"}), PLAN[3],
            ("ask_user", {"question": "Which one?"})]  # fmt: skip
    agent = await built(harness, framework, tmp_path, [Decided()], plan=plan,
                        src=skill_source(tmp_path, NOTED))  # fmt: skip
    first = await Front(served(agent)).run("Pick a store")
    assert first[-1]["outcome"]["type"] == "interrupt", first[-1]
    events = ok(
        await Front(served(agent)).pick(first[-1]["runId"], "pick_region", {"value": "R07"})
    )
    (again,) = views(events)
    assert again["content"]["props"]["note"] == "open"
    assert options(again, 1, "store") == stores_of("R07")


@tool(side_effects="read")
def broken() -> str:
    """Always fails."""
    raise RuntimeError("down")


async def test_a_failed_call_of_a_source_tool_keeps_nothing(
    harness: Harness, tmp_path: Path
) -> None:
    """Only an OK call is kept as a source: a failed one is no stored result of its tool."""
    template = {"view_id": VIEW, "sources": {"items": {"tool": "broken"}}, "component": "Form",
                "props": {}}  # fmt: skip
    target, tools = await BUILDERS["react"](harness, [*TOOLS, broken], tmp_path,
                                            [("broken", {}), PLAN[3]],
                                            skills=skill_source(tmp_path, template))  # fmt: skip
    agent = arm(harness.wrap(target, id="broken"), tools)
    first = await Front(served(agent)).run("go")
    told = [e["content"] for e in first if e["type"] == "TOOL_CALL_RESULT"]
    assert "source items: no stored result of broken" in told[-1], told[-1]


@pytest.mark.parametrize("framework", ["react", "langgraph"])
async def test_a_run_resumed_on_another_harness_shows_its_sources_again(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """The run asks the user, and another Harness resumes it: the model shows the template
    again from the results kept before the pause — their calls are the journal's
    (``Journal.kept_calls``), not the first process's alone."""
    plan = [*PLAN[:3], ("store_note", {"region": "R00", "store": "R00-S00"}),
            ("ask_user", {"question": "Which one?"}), PLAN[3]]  # fmt: skip
    agent = await built(harness, framework, tmp_path, [Decided()], plan=plan,
                        src=skill_source(tmp_path, NOTED))  # fmt: skip
    first = await Front(served(agent)).run("Pick a store")
    (asked,) = first[-1]["outcome"]["interrupts"]
    files = (tmp_path / "files").as_uri()
    async with Harness(config=Settings(files_url=files), runs=harness.runs) as other:
        replica = await built(other, framework, tmp_path / "replica", [Decided()], plan=plan,
                              src=skill_source(tmp_path / "replica", NOTED))  # fmt: skip
        resumed = await Front(served(replica)).resume(asked["id"], "R00")
    (shown,) = views(resumed)
    assert shown["content"]["props"]["note"] == "open"
    assert options(shown, 1, "store") == stores_of("R00")


async def test_a_column_named_like_an_empty_source_hides_nothing(
    harness: Harness, tmp_path: Path
) -> None:
    """A node's ``when`` is false over an optional source with no rows only when it reads that
    source as a table: a column or a text of the same name reads the table it names."""
    template = {
        **OPTIONAL,
        "props": {"region": "{{ sql: SELECT 'stores' AS stores FROM regions LIMIT 1 }}"},
        "children": [{"component": "Card", "props": {},
                      "when": "SELECT region AS stores FROM regions WHERE 'stores' <> '' LIMIT 1"},
                     {"component": "Card", "props": {}, "when": "SELECT 1 FROM stores LIMIT 1"}],
    }  # fmt: skip
    agent = await built(harness, "react", tmp_path, [Decided()], plan=[PLAN[0], PLAN[3]],
                        src=skill_source(tmp_path, template))  # fmt: skip
    (shown,) = views(await Front(served(agent)).run("Pick a store"))
    assert shown["content"]["props"]["region"] == "stores"
    assert len(shown["content"]["children"]) == 1  # the one reading regions; stores: no rows
