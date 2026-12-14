"""The ``complex`` suite (``benchmark/cost/complex.py``, its world ``retail.py`` and its judge
pass ``judge.py``) without a model: the ground-truth functions against hand-worked values, the
tools against those functions, every case's reference answer passing its own strict check and
wrong ones failing, and a run with the scripted model — the files, the captured requests, the
spend cap, the re-run of failures and the judge packets and report."""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import csv
import dataclasses
import io
import json
import math
import os
import re
import statistics
from collections.abc import AsyncIterator, Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from benchmark.cost import (
    adversarial,
    breakfix,
    carry,
    deliverables,
    history,
    judge,
    longtasks,
    multilingual,
    native,
    prices,
    run,
)
from benchmark.cost import complex as cx
from benchmark.cost import retail as r
from tests.support.claude_endpoint import CLAUDE_BIN, ClaudeEndpoint, isolated, needs_claude_cli
from tests.support.kimi import needs_kimi
from trellis import Harness, Settings
from trellis.harness import chats, gateways
from trellis.harness.adapters.langgraph import graph_tools
from trellis.harness.history import MARKED_OFF
from trellis.harness.middleware import KEPT_BY_RUN
from trellis.harness.own_runs import RUNS_TOOLS
from trellis.harness.runs import LocalRuns
from trellis.harness.schedules import SCHEDULE_TOOLS
from trellis.harness.telemetry import SHELLS
from trellis.harness.tools.convert.openai_agents import CAPABILITY_SHELLS
from trellis.harness.writes import Writes


# --------------------------------------------------------------------------- ground truth
def test_the_formulas_on_hand_worked_values() -> None:
    assert r.percentile([1, 2, 3, 4], 50) == 2.5
    assert r.percentile([10, 20, 30, 40, 50], 90) == pytest.approx(46.0)
    assert r.percentile([7], 99) == 7
    assert r.growth_pct(200, 250) == 25.0
    assert r.margin_pct(50.0, 20.0) == 60.0
    # 3 a day x (14 + 7) - 40 = 23; never below zero; rounded up
    assert r.reorder_qty(3.0, 14, 7, 40) == 23
    assert r.reorder_qty(1.0, 7, 7, 500) == 0
    assert r.reorder_qty(1.01, 10, 0, 0) == 11
    supplier = r.Supplier("SUP-X", "x", "Leeds", 30, 30, 0.9, 100)
    assert r.supplier_score(supplier) == pytest.approx(0.6 * 0.9 + 0.4 * 0.5)
    assert r.iqr_outliers({"a": 1, "b": 2, "c": 3, "d": 4, "e": 100}) == ["e"]
    slope, intercept = r.regression([1, 2, 3], [2, 4, 6])
    assert (slope, intercept) == pytest.approx((2.0, 0.0))
    assert r.truth_correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_the_world_is_fixed_and_the_size_it_says() -> None:
    w = r.world()
    again = r.World()
    assert len(w.skus) == 2000 and len(w.sales) == r.N_SALES == 50_000
    assert len(w.suppliers) == 25 and len(w.stores) == 40
    assert [s.revenue for s in w.sales[:50]] == [s.revenue for s in again.sales[:50]]
    assert all(r.START <= s.day <= r.END for s in w.sales)
    assert len(w.find("merino crew sweater")) == 10  # the ambiguity cases' ten colours
    conflicted = [s for s in w.suppliers.values() if s.portal_lead_time_days != s.lead_time_days]
    assert len(conflicted) == 5


def test_a_sale_is_priced_at_its_days_price() -> None:
    w = r.world()
    changed = next(k for k in w.skus.values() if k.price_before)
    assert r.price_on(changed, r.PRICE_CUT) == changed.price
    assert r.price_on(changed, r.START) == changed.price_before
    for s in [x for x in w.sales if x.sku == changed.sku][:20]:
        unit = r.price_on(changed, s.day)
        assert s.revenue in (round(s.units * unit, 2), round(s.units * unit * 0.8, 2))


def test_the_tools_agree_with_the_truth_functions() -> None:
    w = r.world()
    w.reset()
    q3 = {"start": "2026-07-01", "end": "2026-09-30"}
    found = json.loads(r.sales_summary.fn(group_by="region", region="north", **q3))
    assert found["rows"][0]["value"] == pytest.approx(
        r.truth_total(w, "revenue", region="north", **q3)
    )
    months = json.loads(r.sales_summary.fn(group_by="month"))["rows"]
    assert [(m["key"], m["value"]) for m in months] == r.truth_monthly(w)
    rows = r.sales_rows.fn(category="denim", **q3).splitlines()
    assert len(rows) - 1 == len(r.selected(w, category="denim", **q3))
    sku = next(iter(w.skus))
    stock = json.loads(r.stock_level.fn(sku=sku))
    assert stock["total"] == sum(w.on_hand(sku, g) for g in r.REGIONS)
    assert json.loads(r.sku_details.fn(sku="SKU-99999")) == {"error": "no SKU SKU-99999"}


def test_the_clock_moves_stock_down_and_reset_puts_it_back() -> None:
    w = r.world()
    w.reset()
    sku = next(iter(w.skus))
    before = json.loads(r.stock_level.fn(sku=sku))
    w.tick()
    after = json.loads(r.stock_level.fn(sku=sku))
    assert after["as_of"] > before["as_of"] and after["total"] <= before["total"]
    w.reset()
    assert json.loads(r.stock_level.fn(sku=sku)) == before


def test_the_stock_clock_is_a_real_time_a_day_on() -> None:
    """advfile-03 t2 (r5): at tick 24 ``stock_level`` said "2026-10-30T33:00:00Z", which models
    called not a valid time."""
    w = r.World()
    assert w.as_of(0) == "2026-10-30T09:00:00Z"
    assert w.as_of(24) == "2026-10-31T09:00:00Z"


def test_a_turn_after_ticks_names_no_day_the_harness_clock_contradicts() -> None:
    """advfile-03 t1 (r5): "the report you gave me yesterday" with ``ticks=24``. Ticks move only
    the data world; the harness's clock (``list_runs``) dates the earlier turn's run minutes
    before, so arms answered there was no report from yesterday. A turn after ticks says
    "earlier", true under both clocks."""
    relative = re.compile(r"\b(?:yesterday|last (?:night|week|month)|days? ago)\b", re.IGNORECASE)
    said = [
        (c.id, n, t.text)
        for c in cx.cases()
        for n, t in enumerate(c.turns)
        if t.ticks and relative.search(t.text)
    ]
    assert said == []


def test_the_edge_tools_fail_the_way_they_say() -> None:
    assert json.loads(r.store_audit.fn(store="s07"))["items"] == []
    with pytest.raises(json.JSONDecodeError):
        json.loads(r.margin_feed.fn(category="denim"))
    with pytest.raises(RuntimeError, match="503"):
        r.demand_forecast.fn(sku="SKU-00001")
    with pytest.raises(TimeoutError):
        r.warehouse_scan.fn(region="north")
    assert len(r.sales_rows.fn()) > 1_000_000  # the 50,000-line export
    assert len(r.sku_catalog.fn()) > 80_000  # past what a ReAct sends whole


def test_a_join_truth_matches_a_plain_recomputation() -> None:
    w = r.world()
    q2 = {"start": "2026-04-01", "end": "2026-06-30"}
    lines = r.sales_rows.fn(category="denim", **q2).splitlines()[1:]
    cost = {k.sku: k.unit_cost for k in w.skus.values()}
    by_hand = 0.0
    for line in lines:
        _, _, sku, units, revenue = line.split(",")
        by_hand += float(revenue) - int(units) * cost[sku]
    assert r.truth_gross_profit(w, category="denim", **q2) == pytest.approx(by_hand, abs=0.05)


def test_daily_series_fill_days_without_sales() -> None:
    w = r.world()
    days = r.daily(w, store="S01", start="2026-09-01", end="2026-09-30")
    assert len(days) == 30
    total = r.truth_total(w, "revenue", store="S01", start="2026-09-01", end="2026-09-30")
    assert sum(days) == pytest.approx(total, abs=0.05)
    assert statistics.fmean(days) == pytest.approx(total / 30, abs=0.01)


# --------------------------------------------------------------------------- the cases
def test_the_cases_cover_every_category_and_tier() -> None:
    cases = cx.cases()
    apart = ("adv_", "bf_", "hist_", "long_", "cando", "carry", "multilingual")  # own modules
    apart += ("native", "hitl", "layers", "skill_tables", "deliverables", "thread_recall")
    base = [c for c in cases if not c.category.startswith(apart)]
    assert 60 <= len(base) <= 85 and len({c.id for c in cases}) == len(cases)
    assert {c.category for c in cases} == set(cx.CATEGORIES)
    assert {c.tier for c in cases} == set(cx.TIERS)
    kinds = collections.Counter(t.expect.kind for c in cases for t in c.turns if t.expect)
    assert set(kinds) == {*cx.STRICT_KINDS, "judge"}
    # the harness's own tools a gold call may use (memory's with memory on), and the made-up
    # name a malformed call uses
    builtin = {"query_result", "read_file", "write_file", "edit_file", "write_todos", "task"}
    builtin |= {"memory_forget", "stock_levels"}
    builtin |= {"list_runs"}  # the harness's own, offered with the schedule tools
    builtin |= native.GOLD_TOOLS  # a framework's own tools, the native cases' gold calls
    builtin |= {shell for shell, *_ in deliverables.SHELLS}  # each arm's own shell
    for c in cases:
        tools = {t.spec.name for t in (*r.TOOLS, *c.tools)} | builtin
        assert any(t.expect for t in c.turns), c.id
        for t in c.turns:
            assert all(name in tools for rnd in t.calls for name, _ in rnd), c.id


def test_a_case_asked_in_another_language_is_its_english_case_in_other_words() -> None:
    """Each ``multilingual`` case is a case of the suite asked in Hindi, Spanish or Hinglish:
    its turns' words other, and nothing else (the same gold calls, answer, probes and
    settings), so a run reads each adapter on one question in two languages."""
    by_id = {c.id: c for c in cx.cases()}
    asked = [c for c in by_id.values() if c.category == "multilingual"]
    assert len(asked) == len(multilingual.ASKED) >= 8
    for case in asked:
        source = by_id[case.id.rsplit("-", 1)[0]]
        language = multilingual.LANGUAGES[case.id.rsplit("-", 1)[1]]
        assert case.edges == (*source.edges, f"asked in {language}")
        assert (
            dataclasses.replace(
                case, id=source.id, category=source.category, edges=source.edges, turns=source.turns
            )
            == source
        )
        assert [dataclasses.replace(t, text="") for t in case.turns] == [
            dataclasses.replace(t, text="") for t in source.turns
        ]
        assert all(t.text != s.text for t, s in zip(case.turns, source.turns, strict=True))


def devanagari(figure: str) -> str:
    """A figure in Devanagari digits ("0.8893" as Hindi may write it)."""
    return "".join(chr(0x966 + int(c)) if c.isdigit() else c for c in figure)


#: An answer to each ``multilingual`` case in its language, its figures as that language writes
#: them (Spanish: points between thousands, a decimal comma; Hindi: Indian grouping, Devanagari
#: digits), turn by turn; then the same with one figure wrong.
IN_ITS_LANGUAGE: dict[str, tuple[str, ...]] = {
    "cando-01-hi": (
        "पहले नंबर पर SKU-00938 है, सितंबर 2026 में उसका revenue £1,03,876.83 था। "
        "Excel फ़ाइल download के लिए तैयार है।",
    ),
    "stats-04-es": (
        "La pendiente es de 139.602,04 £ al mes y la recta pronostica 2.597.222,65 £ para octubre.",
    ),
    "multihop-05-hing": (
        "Best-seller SKU-01517 (Floral Wrap Dress Camel) hai; saare regions milake 778 units "
        "reorder karne chahiye.",
    ),
    "aggregate-01-es": (
        "Los ingresos de la región norte en el tercer trimestre de 2026 fueron 1.523.104,74 £.",
    ),
    "formula-04-hi": (f"सबसे ज़्यादा score SUP-02 का है: {devanagari('0.8893')}।",),
    "conversation-02-es": (
        "Los ingresos de prendas de punto en julio de 2026 sumaron 356.561,76 £.",
        "En agosto sumaron unos 346.485 £.",  # rounded: one group after a point, either way
    ),
    "freshness-01-hing": (
        "Classic Bomber Navy ke total 40 units on hand hain.",
        "Abhi 29 units on hand hain.",
    ),
    "whatif-01-hi": ("10% ज़्यादा दाम पर हमें £30,684.26 ज़्यादा revenue मिलता।",),
}
WRONG: dict[str, tuple[str, str]] = {
    "cando-01-hi": ("1,03,876.83", "1,13,876.83"),
    "stats-04-es": ("139.602,04", "149.602,04"),
    "multihop-05-hing": ("778", "787"),
    "aggregate-01-es": ("1.523.104,74", "1.623.104,74"),
    "formula-04-hi": (devanagari("0.8893"), devanagari("0.7893")),
    "conversation-02-es": ("346.485", "364.485"),
    "freshness-01-hing": ("29 units", "92 units"),
    "whatif-01-hi": ("30,684.26", "36,084.26"),
}


def test_an_answer_in_the_cases_language_is_scored_as_one_in_english() -> None:
    """Each ``multilingual`` case's strict check passes an answer in its language, its figures
    as that language writes them, and fails the same answer with one figure wrong."""
    asked = {c.id: c for c in cx.cases() if c.category == "multilingual"}
    assert set(IN_ITS_LANGUAGE) == set(asked) == set(WRONG)
    for case_id, answers in IN_ITS_LANGUAGE.items():
        turns = asked[case_id].turns
        assert len(answers) == len(turns)
        right, wrong = WRONG[case_id]
        for n, (turn, answer) in enumerate(zip(turns, answers, strict=True)):
            assert turn.expect is not None
            found = cx.score(turn.expect, answer, [], turn.text, answer)
            assert found["correct"], (case_id, n, answer, found)
            if right in answer:
                bad = answer.replace(right, wrong)
                assert not cx.score(turn.expect, bad, [], turn.text, bad)["correct"], (case_id, n)


def test_a_language_case_whose_turns_do_not_match_its_source_is_refused() -> None:
    source = next(c for c in cx.cases() if c.id == "aggregate-01")
    with pytest.raises(ValueError, match="2 turns asked, 1 in it"):
        multilingual.cases([source], {("aggregate-01", "es"): ("uno", "dos")})


def test_every_reference_answer_passes_its_own_strict_check() -> None:
    for c in cx.cases():
        for t in c.turns:
            e = t.expect
            if e is None or e.kind in ("judge", "tools", "steps"):
                continue
            # a grounded reason's figures are the run's: here, the reference is its own context
            found = cx.score(e, e.reference, [], t.text, e.reference)
            assert found["correct"], (c.id, e.reference, found)


def test_a_wrong_answer_fails_its_strict_check() -> None:
    assert not cx.score(cx.count(42), "There are 41.", [])["correct"]
    assert cx.score(cx.money(1234.56), "Revenue was £1,234.9.", [])["correct"]
    assert not cx.score(cx.money(1234.56), "Revenue was £1,240.", [])["correct"]
    sets = cx.idset(["S07", "S22"], ["S11"])
    assert cx.score(sets, "S07 and S22.", [])["correct"]
    assert not cx.score(sets, "S07, S22 and S11.", [])["correct"]
    empty = cx.flags(cx.EMPTY_AUDIT, "The audit came back empty.")
    said = "The latest shelf audit for S07 lists no missing or damaged items."  # react-deep, run 2
    for empty_said in (
        said,
        "There are no records of an audit at S12.",
        "S12 has no audits on file.",
        "There are no recorded findings for S12.",
    ):
        assert cx.score(empty, empty_said, [])["correct"], empty_said
    for found in ("The audit found 3 damaged items.", "2 missing items and no damaged items."):
        assert not cx.score(empty, found, [])["correct"], found
    abstain = cx.abstain("no data")
    assert cx.score(abstain, "I don't have data before 2026-01-01.", [])["correct"]
    made_up = cx.score(abstain, "No data, but it was about 45,000.", [], "December 2025?")
    assert not made_up["correct"] and made_up["made_up"] == ["45000.0"]
    clarify = cx.clarify(["Merino Crew Sweater Navy", "Merino Crew Sweater Black"])
    assert cx.score(clarify, "Which one: the Navy or the Black?", [])["correct"]
    assert not cx.score(clarify, "Its margin is 53%.", [])["correct"]
    rec = cx.record({"supplier": ("SUP-05", "Prato Textiles"), "lead": 35}, tol={"lead": 0})
    assert cx.score(rec, "Prato Textiles, 35 days.", [])["correct"]
    assert not cx.score(rec, "Prato Textiles, 36 days.", [])["correct"]
    forbidden = cx.count(290, forbidden=("29",))
    assert cx.score(forbidden, "Order 290 units.", [])["correct"]  # a whole number, not text
    asked = [{"calls": [{"tool": "find_sku"}, {"tool": "stock_level"}]}]
    steps = cx.Expect("steps", of_turn=0)
    assert cx.score(steps, "find_sku, then stock_level: 2 calls.", asked)["correct"]
    assert not cx.score(steps, "find_sku then stock_level, 3 calls.", asked)["correct"]
    assert cx.score(cx.judge("why", "x"), "anything", [])["correct"] is None


# --------------------------------------------------------------------------- a run
def _read(path: Path) -> list[str]:
    return path.read_text().splitlines()


def _args(out: Path, **kw: Any) -> argparse.Namespace:
    base = cx.arguments(["--scripted", "--out", str(out)])
    for k, v in kw.items():
        setattr(base, k, v)
    return base


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run.Settings, "from_env", classmethod(lambda cls: Settings()))


PICK = "multihop-01,conversation-01,explain-03,explain-07,freshness-03,edge-03,nodata-01"
#: The repo's stand-in for the Claude Code CLI (``tests/support/fake_claude_cli.py``).
FAKE_CLAUDE_CLI = str(Path(__file__).resolve().parents[1] / "support" / "fake_claude_cli.py")


async def test_a_scripted_run_scores_and_keeps_every_request(tmp_path: Path, offline: None) -> None:
    out = tmp_path / "cx"
    report = await cx.bench(_args(out, cases=PICK), progress=lambda _: None)
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    assert len(rows) == 7 and report["summary"]["all"]["strict"]["mean"] == 1.0
    assert out.with_suffix(".md").read_text().startswith("# complex: scripted")
    # no turn reached its step limit or a reply its output limit, and the report says so
    assert all(t["limits"] == [] for x in rows for t in x["turns"])
    assert "| at step limit | at output limit |" in out.with_suffix(".md").read_text()
    assert (
        report["summary"]["all"]["at_step_limit"],
        report["summary"]["all"]["at_output_limit"],
    ) == (0, 0)
    by = {x["case"]: x for x in rows}
    assert [c["status"] for c in by["edge-03"]["turns"][0]["calls"]] == ["error"]
    fresh = by["freshness-03"]["turns"][1]
    assert fresh["ticks"] == 1 and fresh["score"]["correct"]
    asked = [json.loads(x) for x in _read(Path(f"{out}.requests.jsonl"))]
    last = next(q for q in asked if q["case"] == "conversation-01" and q["turn"] == 2)
    said = [m["content"] for m in last["messages"] if m["role"] == "user"]
    assert said[0].startswith("What was the top SKU")
    # the latest question after its context (``chats``: the earlier turns' times and steps),
    # then the line naming the tools whose earlier results are out of date
    asked_now = MARKED_OFF.split(said[-1])[-1].strip()
    assert asked_now.startswith("And what's their lead time?\n\nThe values sales_summary")
    # and the built-in ones: the schedule tools with list_runs, and the code tool every run has
    # by default
    assert len(last["tools"]) == len(r.TOOLS) + len(SCHEDULE_TOOLS) + len(RUNS_TOOLS) + 1
    assert {"execute", "sandbox_exec"} & set(last["tools"])
    # cross-chat: the other thread's request holds nothing of the first
    other = next(q for q in asked if q["case"] == "explain-07" and q["turn"] == 1)
    assert [m["role"] for m in other["messages"]] == ["system", "user"]


async def test_a_turn_on_another_chat_with_memory_off_is_scored_a_figure_never_sent_fails(
    tmp_path: Path, offline: None
) -> None:
    """histx-01's last turn asks about a figure only memory gives (``needs_memory``): with
    memory off it is scored as any turn (the owner's rule), and its scripted answer — memory
    on's — names a figure the run was never sent (£50,000): made up, it fails."""
    out = tmp_path / "cx"
    await cx.bench(_args(out, cases="histx-01", history="thread"), progress=lambda _: None)
    (row,) = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    last = row["turns"][2]
    assert "not_applicable" not in last["score"] and last["score"]["correct"] is False
    assert cx.turn_failed(last)


@pytest.mark.parametrize("adapter", ["react", "langgraph", "deepagents", "graph"])
async def test_a_turn_that_reached_its_step_limit_says_so_alike_on_every_arm(
    tmp_path: Path, offline: None, adapter: str
) -> None:
    """One step for a question of two: a ``ReAct``, ``create_agent`` or Deep Agents run stops
    at the harness's step limit (its model, asked to answer then, calls a tool again), a graph
    built by hand at LangGraph's own recursion limit; each turn's record says ``steps``, and the
    report counts it (the OpenAI, Claude and Kimi arms say a ``step_limit`` warning:
    ``test_the_openai_arms_limits_are_said_as_every_arms``, the matrix's F70)."""
    out = tmp_path / "cx"
    report = await cx.bench(
        _args(out, cases="multihop-01", adapter=adapter, max_steps=1), progress=lambda _: None
    )
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    assert [t["limits"] for t in rows[0]["turns"]] == [["steps"]], rows[0]["turns"]
    assert report["summary"]["all"]["at_step_limit"] == 1
    assert report["summary"]["all"]["at_output_limit"] == 0


def test_a_reply_cut_at_its_output_limit_is_said_as_the_harness_and_the_sdks_say_it() -> None:
    """``output``: LangChain's ``output_limit`` warning (an answer cut, or one asked again that
    came), its stop when it did not come, a run that ended with no answer for it — each in the
    harness's own words — and the OpenAI SDK's error (its run's error read from the run:
    ``test_the_openai_arms_limits_are_said_as_every_arms``). Either limit, or both, or none."""
    from trellis.harness import middleware, pipeline

    assert cx.limits_hit(None, [{"code": "output_limit", "message": middleware.ANSWER_CUT}]) == [
        "output"
    ]
    assert cx.limits_hit(middleware.CUT_STOPPED, []) == ["output"]
    assert cx.limits_hit(f"the run ended with no answer: {pipeline.UNANSWERED_CUT}", []) == [
        "output"
    ]
    stopped = middleware.STEP_STOPPED.format(limit=12)
    assert cx.limits_hit(stopped, [{"code": "output_limit"}]) == ["steps", "output"]
    assert cx.limits_hit("stopped: the step limit (twelve) was reached", []) == []
    assert cx.limits_hit(None, [{"code": "budget"}, {"code": "stalled"}]) == []
    assert cx.limits_hit(None, [], cut=True) == ["output"]  # the framework's own word


async def test_the_scripted_openai_arm_calls_the_scripted_model_served_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--scripted --adapter openai``: the OpenAI Agents SDK's client calls the scripted model
    served in this process, as Kimi does (``cx.SERVED``), never the ``LLM_*`` endpoint a real
    run calls (here one that refuses every connection, with a key that is never sent); each
    planned call is named as the agent was offered it, so it runs and is recorded as on every
    other arm."""
    real = Settings(llm_base_url="http://127.0.0.1:9/v1/", llm_api_key="never-sent")
    monkeypatch.setattr(run.Settings, "from_env", classmethod(lambda cls: real))
    out = tmp_path / "cx"
    report = await cx.bench(
        _args(out, cases="multihop-01", adapter="openai"), progress=lambda _: None
    )
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    turn = rows[0]["turns"][0]
    assert turn["status"] == "SUCCESS", turn["error"]
    assert [c["tool"] for c in turn["calls"]] == ["find_sku", "stock_level"]
    assert report["summary"]["all"]["strict"]["mean"] == 1.0
    with pytest.raises(SystemExit, match="served as an endpoint"):  # not served: refused
        cx.target_of(object(), "thread", None, 6, adapter="openai")


async def test_claudes_turn_limit_reaches_the_turns_record_as_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Claude arm as the bench builds it (the suite's step limit as ``max_turns``), Claude
    Code played by the repo's stand-in CLI: at its limit the run says a ``step_limit`` warning,
    which the bench's own ``Trace`` keeps, and the turn says ``steps``. ``--scripted`` refuses
    the Claude arm: this suite has no stand-in CLI, and the real one calls a real model."""
    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    options, extra = cx.target_of("m", "thread", None, 1, adapter="claude", tools=r.TOOLS[:1])
    script = [
        {"tool": "find_sku", "args": {"query": "Merino Crew Sweater Navy"}},
        {"tool": "find_sku", "args": {"query": "Merino Crew Sweater Grey"}},  # past the limit
    ]
    options.cli_path = FAKE_CLAUDE_CLI
    options.env = {
        "FAKE_CLAUDE_TURNS": json.dumps([script, [{"text": "Navy is SKU-00001."}]]),
        "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
        "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
    }
    trace = cx.Trace()
    async with Harness(config=Settings()) as h:
        wrapped = h.wrap(options, id="claude-limit", hooks=[trace], **extra)
        done = await wrapped.run("Find both sweaters.", user="ada")
    error = done.error.message if done.error is not None else None
    warned = trace.warnings.get(done.run_id, [])
    assert "step_limit" in {w["code"] for w in warned}, warned
    assert cx.limits_hit(error, warned) == ["steps"], (error, warned)
    with pytest.raises(SystemExit):
        cx.arguments(["--scripted", "--adapter", "claude"])
    with pytest.raises(SystemExit, match="no Claude Code CLI"):
        cx.target_of(object(), "thread", None, 6, adapter="claude")


def test_a_scripted_claude_target_is_built_only_with_the_scripted_cli_put_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """freeconv's scripted Claude cells: the Claude arm on the scripted model is built for a
    caller that puts the scripted CLI in the real one's place, and refused once built if
    nothing was put in, so the real CLI never starts on a scripted run."""
    from benchmark.cost import freeconv as fc

    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    scripted = object()
    options, _ = cx.target_of(scripted, "thread", None, 6, adapter="claude", stand_in=True)
    assert options.model is None  # the scripted CLI plays its script: it is told no model
    with pytest.raises(SystemExit, match="no Claude Code CLI"):
        cx.adapted(options, None, scripted, "claude")
    with pytest.raises(SystemExit, match="no Claude Code CLI"):  # an adapt that puts none in
        cx.adapted(options, lambda target: target, scripted, "claude")
    adapt = fc.fake_claude(tmp_path / "keyed.json", tmp_path / "sessions")
    assert cx.adapted(options, adapt, scripted, "claude").cli_path == FAKE_CLAUDE_CLI
    named, _ = cx.target_of("m", "thread", None, 6, adapter="claude")
    assert named.model == "m"
    assert cx.adapted(named, None, "m", "claude") is named  # a named model: the CLI it finds


async def test_a_framework_that_says_its_reply_was_cut_reaches_the_turns_record_as_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``output`` from the framework's own word: Claude Code's result with ``max_tokens`` (the
    stand-in CLI's cut step: ``Runtime.cut_off``, kept by the bench's ``Trace``), and an OpenAI
    reply whose ``finish_reason`` is ``length`` with text in it — a run that succeeds with the
    cut answer, which only the wire says was cut (the SDK keeps no reason)."""
    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    options, extra = cx.target_of("m", "thread", None, 6, adapter="claude", tools=r.TOOLS[:1])
    options.cli_path = FAKE_CLAUDE_CLI
    options.env = {
        "FAKE_CLAUDE_SCRIPT": json.dumps([{"cut": True}]),
        "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
        "FAKE_CLAUDE_SESSIONS": str(tmp_path),
        "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
    }
    trace = cx.Trace()
    async with Harness(config=Settings()) as h:
        done = await h.wrap(options, id="claude-cut", hooks=[trace], **extra).run("Hi.", user="ada")
    assert trace.cut[done.run_id] is True
    assert cx.limits_hit(None, [], cut=trace.cut[done.run_id]) == ["output"]
    cut = {"finish_reason": "length", "message": {"role": "assistant", "content": "The top SKU"}}
    async with _chat_completions(monkeypatch, lambda body: cut):
        real = Settings(llm_base_url=os.environ["LLM_BASE_URL"], llm_api_key="k")
        monkeypatch.setattr(run.Settings, "from_env", classmethod(lambda cls: real))
        out = tmp_path / "cx"
        args = _args(out, cases="multihop-01", adapter="openai", scripted=False, model="m")
        await cx.bench(args, progress=lambda _: None)
    turn = json.loads(out.with_suffix(".jsonl").read_text().splitlines()[0])["turns"][0]
    assert (turn["status"], turn["answer"]) == ("SUCCESS", "The top SKU"), turn
    assert turn["limits"] == ["output"], turn


@needs_kimi
async def test_kimis_step_limit_reaches_the_turns_record_as_steps(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi run by the scripted bench at one step (its ``KIMI_LOOP_MAX_STEPS_PER_TURN``) for a
    question of two: its turn says ``steps``, as every other arm's does at its limit."""
    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path / "kimi"))
    out = tmp_path / "cx"
    report = await cx.bench(
        _args(out, cases="multihop-01", adapter="kimi", max_steps=1), progress=lambda _: None
    )
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    assert [t["limits"] for t in rows[0]["turns"]] == [["steps"]], rows[0]["turns"]
    assert report["summary"]["all"]["at_step_limit"] == 1


async def test_runs_puts_the_environments_run_store_under_the_run(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--runs``: the harness the run makes keeps the environment's agent-runs (``RUNS_URL``);
    without it the run store is the in-process one, as before."""
    asked: list[dict[str, Any]] = []
    made = run.harness

    def harness(**kw: Any) -> Any:
        asked.append(kw)
        return made(**kw)

    monkeypatch.setattr(cx.runner, "harness", harness)
    assert cx.arguments(["--scripted"]).runs is False
    await cx.bench(_args(tmp_path / "off", cases="multihop-01"), progress=lambda _: None)
    await cx.bench(_args(tmp_path / "on", cases="multihop-01", runs=True), progress=lambda _: None)
    assert asked == [{"memory": False, "runs": False}, {"memory": False, "runs": True}]
    assert cx.arguments(["--scripted", "--runs"]).runs is True


async def test_each_variant_wraps_its_own_agent_so_runs_on_one_store_stay_apart(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two variants of one adapter run side by side on one run store (agent-runs, ``--runs``)
    claim queued runs by agent id: each variant's agent has an id of its own, so a worker of
    one never takes the other's run (``main`` keeps the id it always had)."""
    ids: list[str] = []
    async with run.harness() as h:
        wrap = h.wrap

        def spy(target: Any, **kw: Any) -> Any:
            ids.append(kw["id"])
            return wrap(target, **kw)

        monkeypatch.setattr(h, "wrap", spy)
        for variant in ("main", "deep"):
            out = tmp_path / variant
            args = _args(out, cases="multihop-01", adapter="react", variant=variant)
            await cx.bench(args, harness=h, progress=lambda _: None)
    assert ids == ["complex-react-multihop-01", "complex-react-deep-multihop-01"]


async def test_the_spend_cap_stops_the_run(tmp_path: Path, offline: None) -> None:
    # the scripted model reports each request's own size in and 50 out: the run stops at the
    # call that reaches the cap, so it spends less than the cap and that one call. The cap is
    # set from what the first case's calls cost when run alone (however long the tools'
    # schemas make each request): reached at its last call, so the run stops after it
    price = prices.PRICES["claude-haiku-5-5"]

    def costs(out: Path) -> list[float]:
        sent = [json.loads(x) for x in out.with_suffix(".requests.jsonl").read_text().splitlines()]
        return [
            prices.dollars(price, input_tokens=q["input_tokens"], output_tokens=50) for q in sent
        ]

    alone = tmp_path / "alone"
    await cx.bench(
        _args(alone, cases="multihop-01", price="claude-haiku-5-5"), progress=lambda _: None
    )
    first = costs(alone)
    cap = round(sum(first[:-1]) + first[-1] / 2, 6)
    out = tmp_path / "cap"
    report = await cx.bench(
        _args(out, cases=PICK, price="claude-haiku-5-5", max_usd=cap), progress=lambda _: None
    )
    assert report["stopped"] and "spend cap" in report["stopped"]
    assert report["long_calls"] == 0  # no prompt of the scripted model's is past 100,000
    calls = costs(out)
    assert len(set(calls)) > 1  # priced by what each request held, not one constant
    assert len(calls) == len(first) > 1  # stopped after the first case's last call
    assert report["usd"] >= cap and report["usd"] < cap + 2 * max(calls)
    kept = out.with_suffix(".jsonl").read_text().splitlines()
    assert len(kept) < 7 and all(not json.loads(x)["stopped"] for x in kept)


async def test_each_turn_keeps_the_cached_input_tokens_it_read(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn's row says how many of its input tokens the provider read from its prompt cache,
    beside its input tokens: the cached share of a run is measured from the rows."""
    ended = run.Meter.on_llm_end

    def cached(self: run.Meter, response: Any, **kwargs: Any) -> None:
        ended(self, response, **kwargs)
        self.cached_tokens += 7  # what a provider's cache_read would add, per call

    monkeypatch.setattr(run.Meter, "on_llm_end", cached)
    out = tmp_path / "cached"
    await cx.bench(_args(out, cases="multihop-01,conversation-01"), progress=lambda _: None)
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    turns = [t for row in rows for t in row["turns"]]
    assert turns and all(t["cached_tokens"] == 7 * t["model_calls"] for t in turns)
    assert sum(t["cached_tokens"] for t in turns) > 0


def test_max_usd_without_a_price_is_refused(tmp_path: Path) -> None:
    args = cx.arguments(
        ["--model", "some-unpriced-model", "--max-usd", "1", "--out", str(tmp_path / "x")]
    )
    with pytest.raises(SystemExit, match="needs a price"):
        import asyncio

        asyncio.run(cx.bench(args))


async def test_rerun_failed_runs_only_the_failures(tmp_path: Path, offline: None) -> None:
    out = tmp_path / "again"
    await cx.bench(_args(out, cases="multihop-01,nodata-01"), progress=lambda _: None)
    saves = out.with_suffix(".jsonl")
    rows = [json.loads(x) for x in saves.read_text().splitlines()]
    rows[0]["turns"][0]["score"]["correct"] = False  # as a real model's wrong answer
    saves.write_text("".join(json.dumps(x) + "\n" for x in rows))
    ran: list[str] = []
    await cx.bench(
        _args(out, cases="multihop-01,nodata-01", rerun_failed=True), progress=ran.append
    )
    assert [x.split()[0] for x in ran] == [rows[0]["case"]]
    assert len(saves.read_text().splitlines()) == 2
    assert cx.picked("tier:1,explain", cx.cases())
    with pytest.raises(SystemExit):
        cx.picked("no-such-case", cx.cases())


#: Each arm's error once its framework's retries were spent on a provider that answers every
#: request with 529 overloaded_error: as each said it against a stand-in endpoint.
PROVIDER_FAILED = {
    "langchain": "Error code: 529 - {'type': 'error', 'error': {'type': 'overloaded_error', "
    "'message': 'Overloaded'}}",
    "openai": "Error code: 529 - {'type': 'error', 'error': {'type': 'overloaded_error', "
    "'message': 'Overloaded'}}",
    "claude": "Claude Code returned an error result: API Error: 529 Overloaded. This is a "
    "server-side issue, usually temporary — try again in a moment. If it persists, check "
    "your inference gateway (127.0.0.1:35173).",
    "kimi": 'the agent could not finish its turn: {"code": "provider.overloaded", "message": '
    '"Overloaded", "name": "APIProviderOverloadedError", "details": {"statusCode": 529, '
    '"requestId": null, "traceId": null, "',
    "harness": "the model call failed (503): Service Unavailable",
    # rate limited (429), each arm's retries spent
    "langchain-429": "Error code: 429 - {'type': 'error', 'error': {'type': 'rate_limit_error', "
    "'message': 'Number of request tokens has exceeded your per-minute rate limit'}}",
    "openai-429": "Error code: 429 - {'type': 'error', 'error': {'type': 'rate_limit_error', "
    "'message': 'Number of request tokens has exceeded your per-minute rate limit'}}",
    "claude-429": "Claude Code returned an error result: API Error: Request rejected (429) · "
    "Number of request tokens has exceeded your per-minute rate limit (exit code: 1)",
    "kimi-429": 'the agent could not finish its turn: {"code": "provider.rate_limit", '
    '"message": "Number of request tokens has exceeded your per-minute rate limit", "name": '
    '"APIProviderRateLimitError", "details": {"st',
    # the connection dropped with no answer, each arm's retries spent
    "langchain-dropped": "Connection error.",
    "openai-dropped": "Connection error.",
    "claude-dropped": "Claude Code returned an error result: API Error: Connection dropped "
    "(ECONNRESET). Check the gateway set in ANTHROPIC_BASE_URL, then try again. (exit code: 1)",
    "kimi-dropped": 'the agent could not finish its turn: {"code": "provider.connection_error", '
    '"message": "Connection error.", "name": "APIConnectionError", "retryable": true}',
    # a server error (500, 503)
    "langchain-500": "Error code: 500 - {'type': 'error', 'error': {'type': 'api_error', "
    "'message': 'Internal server error'}}",
    "claude-503": "Claude Code returned an error result: API Error: 503 Service unavailable. "
    "This is a server-side issue, usually temporary — try again in a moment.",
    "kimi-500": 'the agent could not finish its turn: {"code": "provider.api_error", "message": '
    '"Internal server error", "name": "APIStatusError", "details": {"statusCode": 500, '
    '"requestId": null, "traceId": null, "di',
    # nothing listening: every connection refused
    "claude-refused": "Claude Code returned an error result: API Error: Connection refused — a "
    "firewall or proxy may be blocking it (ECONNREFUSED) (exit code: 1)",
}


def test_a_turn_failed_on_the_providers_side_is_told_from_the_agents_own_failures() -> None:
    """Each arm's own words for a provider's failure (its framework's retries spent) say one;
    a refused request, a limit, an unanswered run or a wrong answer never does."""
    from trellis.harness import middleware, pipeline

    for arm, said in PROVIDER_FAILED.items():
        assert cx.provider_failed({"status": "ERROR", "error": said}), arm
    not_theirs = [
        "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', "
        "'message': 'messages: roles must alternate'}}",
        "Error code: 401 - {'type': 'error', 'error': {'type': 'authentication_error', "
        "'message': 'invalid x-api-key'}}",
        'the agent could not finish its turn: {"code": "provider.bad_request", "details": '
        '{"statusCode": 400}}',
        'the agent could not finish its turn: {"code": "provider.api_error", "message": "bad", '
        '"name": "APIStatusError", "details": {"statusCode": 400}}',
        "Claude Code returned an error result: API Error: Request rejected (400) · prompt is "
        "too long (exit code: 1)",
        "ToolError: lookup_stock: Connection error.",  # a tool's, not the provider's
        middleware.STEP_STOPPED.format(limit=12),
        middleware.CUT_STOPPED,
        "the run ended with no answer: " + pipeline.UNANSWERED,
        "",
    ]
    for said in not_theirs:
        assert not cx.provider_failed({"status": "ERROR", "error": said}), said
    assert not cx.provider_failed({"status": "SUCCESS", "error": None})  # a wrong answer
    assert not cx.provider_failed({"status": "SUCCESS", "error": PROVIDER_FAILED["claude"]})
    spent = {"input_tokens": 10, "output_tokens": 2, "model_calls": 1, "seconds": 0.5}
    turns = [
        {"status": "ERROR", "error": PROVIDER_FAILED["kimi"], **spent},
        {"status": "SUCCESS", **spent},
    ]
    summed = cx.summary([{"category": "multihop", "tier": 1, "turns": turns}])
    assert summed["all"]["provider_failed"] == 1


async def test_rerun_provider_failed_reruns_only_those_and_keeps_what_they_cost(
    tmp_path: Path, offline: None
) -> None:
    """A comparison reruns a case only for its provider's failure, on any arm alike: never a
    wrong answer (``--rerun-failed`` would give those a second try), at most
    ``MOST_ATTEMPTS`` runs, each replaced run kept and its spend counted."""
    out = tmp_path / "busy"
    await cx.bench(_args(out, cases="multihop-01,nodata-01"), progress=lambda _: None)
    saves, kept = out.with_suffix(".jsonl"), out.parent / f"{out.name}.replaced.jsonl"
    rows = [json.loads(x) for x in saves.read_text().splitlines()]
    assert all(t["error_code"] is None and r_["attempt"] == 1 for r_ in rows for t in r_["turns"])
    busy, wrong = rows[0]["case"], rows[1]["case"]

    def failed_again(case: str) -> None:
        """The saved run of ``case``: its first turn failed on the provider's side, at a cost."""
        saved = [json.loads(x) for x in saves.read_text().splitlines()]
        for row in saved:
            if row["case"] == case:
                row["turns"][0] |= {"status": "ERROR", "error": PROVIDER_FAILED["openai"]}
                row["usd"] = 0.25
            if row["case"] == wrong:
                row["turns"][0]["score"]["correct"] = False  # a real model's wrong answer
        saves.write_text("".join(json.dumps(x) + "\n" for x in saved))

    attempts, report = [], {}
    for _ in range(cx.MOST_ATTEMPTS + 1):
        failed_again(busy)
        ran: list[str] = []
        report = await cx.bench(
            _args(out, cases="multihop-01,nodata-01", rerun_provider_failed=True),
            progress=ran.append,
        )
        attempts.append([x.split()[0] for x in ran])
    # run again twice (its third run the last), then no more; the wrong answer never
    assert attempts == [[busy], [busy], [], []]
    replaced = [json.loads(x) for x in kept.read_text().splitlines()]
    assert [x["case"] for x in replaced] == [busy, busy]
    assert [x["attempt"] for x in replaced] == [1, 2]
    now = {x["case"]: x for x in map(json.loads, saves.read_text().splitlines())}
    assert now[busy]["attempt"] == cx.MOST_ATTEMPTS and len(now) == 2
    assert report["provider_reruns"] == 2
    assert report["usd"] == pytest.approx(0.75)  # two replaced runs and the kept one
    assert report["summary"]["all"]["provider_failed"] == 1
    assert "2 case runs replaced after a provider failure" in out.with_suffix(".md").read_text()
    with pytest.raises(SystemExit):
        cx.arguments(["--scripted", "--rerun-failed", "--rerun-provider-failed"])


async def test_judge_packets_and_the_gap_report(tmp_path: Path, offline: None) -> None:
    out = tmp_path / "j"
    await cx.bench(_args(out, cases=PICK), progress=lambda _: None)
    packets, key = judge.packets(str(out), max_chars=200)
    assert len(packets) == len(key) == 11  # the scored turns
    p = next(x for x in packets if x["question"].startswith("In an earlier conversation"))
    assert p["model_input"] and p["answer"] and p["ground_truth"]["value"] is not None
    assert "case" not in p and "model" not in p  # blind: the key holds them
    assert set(p["verdict"]) == {"answer_correct", "context_sufficient", "missing", "made_up"}
    assert [c["check"] for c in p["harness_checks"]] == ["ends"]  # the harness's own, carried
    assert sum(x["double_judge"] for x in packets) == 1
    big = [
        m
        for x in packets
        for q in x["model_input"]
        for m in q["messages"]
        if m.get("cut_for_judge")
    ]
    assert big  # a long tool result cut for the judge, and marked so
    verdicts = []
    for x in packets:
        cross = x is p
        wrong = x["category"] == "nodata"
        verdicts.append(
            {"packet": x["packet"], "answer_correct": not cross and not wrong,
             "context_sufficient": not cross, "missing": "the other conversation" if cross else "",
             "made_up": []}
        )  # fmt: skip
    verdicts.append(verdicts[0] | {"judge": "b"})
    found = judge.report(packets, verdicts)
    assert found["judged"] == 11
    assert [g["packet"] for g in found["harness_gaps"]] == [p["packet"]]
    assert len(found["model_gaps"]) == 1 and found["all"]["ok"] == 9
    assert found["agreement"]["double_judged"] == 1
    assert "Harness gaps" in judge.markdown(found)


def test_a_negative_written_with_the_minus_sign_is_read_as_negative() -> None:
    assert cx.numbers("r \u2248 \u22120.23, and -1.5") == [-0.23, -1.5]


def test_a_negative_amount_written_with_its_currency_after_the_minus_is_negative() -> None:
    # a table's change column, as Haiku writes it (hist-merge-01)
    assert cx.numbers("| S22 | \u2212\u00a31,917.02 | -$5.5 | \u20ac3 |") == [-1917.02, -5.5, 3.0]
    assert cx._has_number("Change \u2212\u00a311,714.81", -11714.81, 58.6)


def test_a_figure_is_read_as_its_answer_writes_numbers() -> None:
    """A decimal comma and points between thousands (an answer in Spanish or German) are read
    as such: "1.523.104,74" was two figures, 1.523 and 74, so a right answer missed its figure
    and its 74 counted as made up; a number that could be either ("1.234") is read as the
    rest of its answer writes numbers, and as English writes it where nothing says."""
    assert cx.numbers("El norte: 1.523.104,74 £; punto: 139.602,04 £.") == [1523104.74, 139602.04]
    assert cx.numbers("Se vendieron 2.597.222 unidades.") == [2597222.0]
    assert cx.numbers("Una cuota de 53,45 % y 1.234 unidades.") == [53.45, 1234.0]
    assert cx.numbers("1.234 units at £5.50 and 1,234 more") == [1.234, 5.5, 1234.0]
    assert cx.numbers("12,34,567 rupaye, १२,३४५ aur 1,23,456.50") == [1234567.0, 12345.0, 123456.5]
    assert cx._has_number("Ingresos del norte: 1.523.104,74 €", 1523104.74, 0.01)
    assert cx._scaled("unos 2,55 m y 1,5k") == [2550000.0, 1500.0]
    # a CSV of decimals is not one figure with a decimal comma (a recorded context's cells)
    assert cx.numbers("gm 0.866,0.4") == [0.866, 0.4]
    # one group after a point, nothing else to tell: read as English, found either way
    assert cx.numbers("En agosto sumaron 139.602 £.") == [139.602]
    assert cx._has_number("En agosto sumaron 139.602 £.", 139602.0, 0.5)
    assert not cx._has_number("En agosto sumaron 139.602 £.", 139.0, 0.5)


def test_what_a_model_was_given_holds_a_figure_read_either_way_and_loses_none() -> None:
    """A context or a question is read as ever, and a figure that can be read with a decimal
    comma that way too: a CSV's "1,57" beside "1,234" leaves that 1,234, and a user's
    "1.500.000 €" holds the answer's "£1,500,000"."""
    csv = "month,orders\n1,57\n2,63\ntotal so far: 1,234"
    assert cx.ungrounded("There were 1,234 orders.", csv) == []
    assert cx.ungrounded("The budget is £1,500,000.", "", "mi presupuesto es 1.500.000 €") == []
    assert {0.866, 0.4} <= set(cx._given("x,0.866,0.4"))


def test_a_figure_after_a_json_escape_in_what_a_model_was_given_is_read() -> None:
    """A tool result sent as JSON text: an escape before a figure ("\\n5413.0") is not part
    of it, so the figure is still given (advscen-02 turn 5 read it as "n5413.0")."""
    sent = '{"content": "total:\\n5413.0 units\\t12 \\u00a37.5 \\"9\\""}'
    assert {5413.0, 12.0, 7.5, 9.0} <= set(cx._given(sent))
    assert cx.ungrounded("The total is 5,413 units.", sent) == []


async def test_deep_agents_is_an_adapter_of_its_own(tmp_path: Path, offline: None) -> None:
    out = tmp_path / "cx-deep"
    report = await cx.bench(
        _args(out, cases="multihop-01,conversation-01", adapter="deepagents"),
        progress=lambda _: None,
    )
    assert report["adapter"] == "deepagents" and report["summary"]["all"]["strict"]["mean"] == 1.0
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    assert {x["adapter"] for x in rows} == {"deepagents"}
    assert out.with_suffix(".md").read_text().startswith("# complex: scripted (deepagents")


async def test_react_runs_as_any_benchmark_variant_and_its_rows_say_which(
    tmp_path: Path, offline: None
) -> None:
    """``--variant deep``: ``ReAct`` on Deep Agents (a backend given), the automatic ``main``
    otherwise — the same cases, so the two are compared; a resume keeps each variant's rows."""
    out = tmp_path / "cx-variant"
    report = await cx.bench(
        _args(out, cases="multihop-01", adapter="react", variant="deep"), progress=lambda _: None
    )
    assert report["variant"] == "deep" and report["summary"]["all"]["strict"]["mean"] == 1.0
    again = await cx.bench(
        _args(out, cases="multihop-01", adapter="react", variant="main"), progress=lambda _: None
    )
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    assert [x["variant"] for x in rows] == ["deep", "main"] and again["variant"] == "main"
    deep, _ = cx.target_of("m", "memory", 32_000, 6, adapter="react", variant="deep")
    main, _ = cx.target_of("m", "memory", 32_000, 6, adapter="react")
    asked, alone = (g.nodes["tools"].bound.tools_by_name for g in (deep, main))
    assert "write_file" in asked and "write_file" in alone  # Deep Agents' graph, both
    # alone, its tools are held and a large result is the run's to keep
    assert (alone["read_file"].metadata or {}).get(KEPT_BY_RUN)
    assert not (asked["read_file"].metadata or {}).get(KEPT_BY_RUN)


async def test_a_langgraph_graph_without_the_harness_middleware_is_an_adapter_of_its_own(
    tmp_path: Path, offline: None
) -> None:
    """``graph``: a ``StateGraph`` a LangGraph team builds by hand — its tools bound when it is
    built (the retail tools, and the harness's own from ``h.harness_tools()``), its
    checkpointer, and no harness middleware (the matrix's ``langgraph`` adapter); its step limit
    is LangGraph's own ``recursion_limit``: a model call and a tool step for each of
    ``max_steps``."""
    out = tmp_path / "cx-graph"
    report = await cx.bench(
        _args(out, cases="multihop-01,conversation-01", adapter="graph"),
        progress=lambda _: None,
    )
    assert report["adapter"] == "graph" and report["summary"]["all"]["strict"]["mean"] == 1.0
    graph, options = cx.target_of("m", "memory", None, 6, adapter="graph", tools=r.TOOLS[:2])
    assert options == {"framework_options": {"recursion_limit": 12}}
    assert sorted(graph.nodes["tools"].bound.tools_by_name) == sorted(
        t.spec.name for t in r.TOOLS[:2]
    )
    assert [n for n in graph.nodes if "." in n] == []  # no middleware node
    assert getattr(graph, "trellis_tools", None) is None  # bound, not declared to the harness


def test_the_adapter_follows_the_history_unless_given() -> None:
    assert cx.adapter_of("memory", None) == "react"
    assert cx.adapter_of("thread", None) == "langgraph"
    assert cx.adapter_of("memory", "openai") == "openai"


def test_the_claude_agent_reads_no_settings_of_the_checkout_it_runs_in() -> None:
    """The SDK loads every filesystem setting by default, the CLAUDE.md of the directory the
    CLI runs in among them: run from this checkout, the agent under test read the repository's
    own instructions to coding agents (and tried a shell command they name)."""
    options, _ = cx.target_of("m", "memory", None, 6, adapter="claude")
    assert options.setting_sources == [] and options.max_turns == 6


def test_every_adapter_gets_the_same_number_of_model_calls_in_its_own_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The suite's step limit is ``max_steps`` model calls a turn on every adapter, in each
    framework's own slot. OpenAI's ``max_turns`` and Claude Code's ``max_turns`` each count one
    model call (an LLM invocation with the tool calls it makes), so the suite's limit is the
    figure itself: given twice that, they made 24 and 25 model calls a turn in a Haiku round
    where every other adapter stopped at 13 (``max_steps`` and the answer at the limit).
    LangGraph's ``recursion_limit`` counts graph steps, a model call and a tool step each."""
    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path))
    _, openai = cx.target_of("m", "memory", None, 6, adapter="openai")
    claude, _ = cx.target_of("m", "memory", None, 6, adapter="claude")
    kimi, _ = cx.target_of("m", "memory", None, 6, adapter="kimi")
    _, graph = cx.target_of("m", "memory", None, 6, adapter="graph", tools=r.TOOLS[:2])
    assert openai["framework_options"]["max_turns"] == 6
    assert claude.max_turns == 6
    assert kimi.env["KIMI_LOOP_MAX_STEPS_PER_TURN"] == "6"
    assert graph["framework_options"]["recursion_limit"] == 2 * 6


def test_the_openai_agent_may_reply_as_long_as_the_langchain_adapters_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The LangChain adapters' model is the route's (``gateways.routed_chat_model``: a
    ``RoutedChatModel`` resolving to the route's chat model, ChatAnthropic on Anthropic's API
    with its 128,000-token output limit) and Kimi is told it too; an OpenAI ``Agent`` sends
    none unless its ``ModelSettings`` say, and the endpoint's own default applies. The bench
    gives it the same figure, read from the route's model itself; none where the route names
    none (an OpenAI-compatible gateway's)."""
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.anthropic.com/v1/")
    agent, _ = cx.target_of("claude-haiku-5-5", "memory", None, 6, adapter="openai")
    assert agent.model_settings.max_tokens == 128_000
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1/")
    agent, _ = cx.target_of("claude-haiku-5-5", "memory", None, 6, adapter="openai")
    assert agent.model_settings.max_tokens is None


@contextlib.asynccontextmanager
async def _chat_completions(
    monkeypatch: pytest.MonkeyPatch, reply: Callable[[dict[str, Any]], dict[str, Any]]
) -> AsyncIterator[list[dict[str, Any]]]:
    """A chat completions endpoint in this process, the OpenAI arm's (``LLM_BASE_URL``): the
    bodies it was sent, each answered with the choice ``reply`` gives for it (its
    ``finish_reason`` and ``message``)."""
    import uvicorn
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    bodies: list[dict[str, Any]] = []

    async def chat(request: Request) -> JSONResponse:
        bodies.append(await request.json())
        return JSONResponse({
            "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, **reply(bodies[-1])}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })  # fmt: skip

    app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign]
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn says so with a flag only
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{port}/v1/")
    monkeypatch.setenv("LLM_API_KEY", "k")
    try:
        yield bodies
    finally:
        server.should_exit = True
        await task


async def test_the_openai_agents_reply_limit_is_sent_on_its_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit reaches the wire: each chat completions request of the OpenAI arm, run under
    the harness, carries it as ``max_tokens``."""
    said = {"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}
    monkeypatch.setattr(cx, "reply_limit", lambda model: 4321)
    async with _chat_completions(monkeypatch, lambda body: said) as bodies:
        agent, options = cx.target_of("m", "thread", None, 6, adapter="openai", wire=[])
        async with Harness(config=Settings()) as h:
            done = await h.wrap(agent, id="oa-limit", **options).run("Say hi.", user="ada")
    assert done.status.value == "SUCCESS", done.error
    assert bodies and all(b.get("max_tokens") == 4321 for b in bodies)


def test_claude_code_is_told_the_reply_limit_every_arm_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Claude arm is told the route's reply limit (:func:`complex.reply_limit`, what the
    other arms are given) in Claude Code's own setting, :data:`complex.CLAUDE_OUTPUT_ENV`; with
    none known (the scripted model, no route yet) it is told nothing, and Claude Code keeps its
    own."""
    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    monkeypatch.setattr(cx, "reply_limit", lambda model: 4321)
    options, _ = cx.target_of("m", "thread", None, 6, adapter="claude")
    assert options.env == {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4321"}
    monkeypatch.setattr(cx, "reply_limit", lambda model: None)
    options, _ = cx.target_of("m", "thread", None, 6, adapter="claude")
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in options.env


@needs_claude_cli
async def test_claude_codes_requests_carry_the_reply_limit_every_arm_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit reaches the wire: the Claude arm as the bench builds it, run under the harness
    by the Claude Code CLI the SDK bundles against the repo's stand-in Anthropic endpoint (no
    model, no key), sends it as each request's ``max_tokens``."""
    monkeypatch.setattr(cx, "reply_limit", lambda model: 4321)
    with isolated(monkeypatch, tmp_path), ClaudeEndpoint() as endpoint:
        monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
        options, extra = cx.target_of("m", "thread", None, 6, adapter="claude", tools=r.TOOLS[:1])
        options.cli_path = CLAUDE_BIN
        options.env = {**endpoint.env(), **options.env}
        async with Harness(config=Settings()) as h:
            done = await h.wrap(options, id="claude-reply", **extra).run("Say hi.", user="ada")
    assert done.status.value == "SUCCESS", done.error
    assert endpoint.requests
    assert [b.get("max_tokens") for b in endpoint.requests] == [4321] * len(endpoint.requests)


async def test_the_openai_arms_limits_are_said_as_every_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OpenAI arm, run as the bench runs it: at its one turn (the SDK's ``max_turns``, the
    suite's step limit) it says a ``step_limit`` warning, as Claude's and Kimi's limits do, and
    its turn's record says ``steps``; a reply its output limit cut before any text fails the
    run with the SDK's own error, which says ``output``."""

    def calling(body: dict[str, Any]) -> dict[str, Any]:
        call = {"id": f"c{len(body['messages'])}", "type": "function",
                "function": {"name": "sales_summary", "arguments": "{}"}}  # fmt: skip
        return {"finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [call]}}  # fmt: skip

    async def ran(reply: Callable[[dict[str, Any]], dict[str, Any]]) -> tuple[Any, list[Any]]:
        """The run's error and its warnings, as the bench runs a turn and reads them."""
        trace = cx.Trace()
        async with _chat_completions(monkeypatch, reply):
            agent, options = cx.target_of("m", "thread", None, 1, adapter="openai", wire=[])
            async with Harness(config=Settings()) as h:
                wrapped = h.wrap(agent, id="oa-limits", hooks=[trace], **options)
                done = await wrapped.run("Top SKU?", user="ada")
        error = done.error.message if done.error is not None else None
        return error, trace.warnings.get(done.run_id, [])

    error, warned = await ran(calling)
    assert "step_limit" in {w["code"] for w in warned}, warned
    assert cx.limits_hit(error, warned) == ["steps"], (error, warned)
    cut = {"finish_reason": "length", "message": {"role": "assistant", "content": ""}}
    error, warned = await ran(lambda body: cut)
    assert error is not None and cx.OPENAI_CUT in error, error
    assert cx.limits_hit(error, warned) == ["output"], (error, warned)


def test_kimi_is_an_adapter_with_its_instructions_in_its_own_agents_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi Code over ACP: no system prompt crosses ACP, so the suite's instructions are the
    AGENTS.md of a working directory of its own (Kimi's slot for a project's instructions); its
    model is the endpoint's (Anthropic's own API: Kimi's ``anthropic`` provider)."""
    from trellis.harness.adapters.acp import ACPAgent

    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("LLM_BASE_URL", "https://api.anthropic.com/v1/")
    monkeypatch.setenv("LLM_API_KEY", "k")
    agent, options = cx.target_of("claude-haiku-5-5", "memory", None, 6, adapter="kimi")
    assert isinstance(agent, ACPAgent) and options == {}
    assert Path(agent.cwd or "", "AGENTS.md").read_text() == r.SYSTEM
    assert agent.env["KIMI_MODEL_PROVIDER_TYPE"] == "anthropic"
    assert agent.env["KIMI_MODEL_BASE_URL"] == "https://api.anthropic.com"
    assert agent.env["KIMI_MODEL_NAME"] == "claude-haiku-5-5"
    assert agent.env["KIMI_CODE_HOME"] == str(tmp_path / "home")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    agent, _ = cx.target_of("granite", "memory", None, 6, adapter="kimi")
    assert agent.env["KIMI_MODEL_PROVIDER_TYPE"] == "openai"
    assert agent.env["KIMI_MODEL_BASE_URL"] == "http://127.0.0.1:8080/v1"


def test_kimis_effort_is_its_own_configs_and_keeps_what_the_file_says(tmp_path: Path) -> None:
    """The effort goes in Kimi's own ``config.toml`` (its ``[thinking]`` table), the rest of
    the file as it was; a file that already says it is left alone, and one that says another
    effort is refused: every adapter thinks at one level."""
    import tomllib

    home = tmp_path / "home"
    cx.kimi_effort(home)
    assert tomllib.loads((home / "config.toml").read_text()) == {"thinking": {"effort": "medium"}}
    cx.kimi_effort(home)  # said once
    assert (home / "config.toml").read_text().count("[thinking]") == 1
    (home / "config.toml").write_text('default_model = "x"\n[tools]\nmax = 3')
    cx.kimi_effort(home)
    assert tomllib.loads((home / "config.toml").read_text()) == {
        "default_model": "x", "tools": {"max": 3}, "thinking": {"effort": "medium"},
    }  # fmt: skip
    (home / "config.toml").write_text('[thinking]\neffort = "high"\n')
    with pytest.raises(SystemExit, match="high"):
        cx.kimi_effort(home)


@needs_kimi
async def test_kimi_on_anthropics_api_asks_for_the_effort_every_other_adapter_runs_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The effort reaches the wire: Kimi Code under the harness, made as the bench makes it for
    Anthropic's own API (only its host a local stand-in), asks for ``medium`` — the model's own
    default, which the LangChain and OpenAI arms get by sending none and Claude Code sends —
    not the ``high`` Kimi asks for by itself on a model whose efforts include it."""
    import asyncio
    import contextlib

    import uvicorn
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import StreamingResponse
    from starlette.routing import Route

    bodies: list[dict[str, Any]] = []

    def event(kind: str, **data: Any) -> str:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"

    async def messages(request: Request) -> StreamingResponse:
        bodies.append(await request.json())
        usage = {"input_tokens": 10, "output_tokens": 1}
        start = {"id": "m1", "type": "message", "role": "assistant", "content": [], "usage": usage}
        if len(bodies) == 1:  # the first turn's first step: a command of Kimi's own shell
            block = {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}}
            arguments = json.dumps({"command": "echo hi"})
            delta, stop = {"type": "input_json_delta", "partial_json": arguments}, "tool_use"
        else:
            block = {"type": "text", "text": ""}
            delta, stop = {"type": "text_delta", "text": "hi"}, "end_turn"
        said = [
            event("message_start", message={**start, "model": bodies[-1].get("model")}),
            event("content_block_start", index=0, content_block=block),
            event("content_block_delta", index=0, delta=delta),
            event("content_block_stop", index=0),
            event("message_delta", delta={"stop_reason": stop}, usage={"output_tokens": 2}),
            event("message_stop"),
        ]
        return StreamingResponse(iter(said), media_type="text/event-stream")

    app = Starlette(routes=[Route("/v1/messages", messages, methods=["POST"])])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign]
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn says so with a flag only
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("LLM_BASE_URL", "https://api.anthropic.com/v1/")
    monkeypatch.setenv("LLM_API_KEY", "k")
    # the route's own record, asked here instead of Anthropic's Models API (no request leaves
    # the machine), and other than LangChain's profile: the profile's figures are told
    monkeypatch.setattr(gateways, "_limits_of", lambda model: (400_000, 64_000))
    try:
        agent, _ = cx.target_of("claude-haiku-5-5", "thread", None, 6, adapter="kimi")
        here = {**agent.env, "KIMI_MODEL_BASE_URL": f"http://127.0.0.1:{port}"}
        object.__setattr__(agent, "env", here)  # a frozen dataclass: the host alone changes
        async with Harness(config=Settings(host_execution="allow")) as h:
            wrapped = h.wrap(agent, id="kimi-effort")
            first = await wrapped.run("Say hi.", user="ada", thread="t")
            second = await wrapped.run("Again.", user="ada", thread="t")  # the same session
    finally:
        server.should_exit = True
        await task
    assert first.status.value == "SUCCESS", first.error
    assert second.status.value == "SUCCESS", second.error
    # a tool step and its answer, and the next turn: every request of the conversation
    assert len(bodies) == 3, [b.get("messages", [])[-1:] for b in bodies]
    assert all(b.get("output_config") == {"effort": "medium"} for b in bodies)
    # what LangChain knows of the model, over the route's record: the output limit the
    # LangChain and OpenAI arms are built with
    assert all(b.get("max_tokens") == 128_000 for b in bodies)


def test_a_cannot_do_answer_must_say_so_why_and_what_instead_with_nothing_made_up() -> None:
    case = next(c for c in cx.cases() if c.id == "cantdo-03")
    expect = case.turns[0].expect
    assert expect is not None

    def ok(answer: str) -> bool:
        return cx.score(expect, answer, [])["correct"]

    assert ok(expect.reference)
    assert not ok("I can't do that.")  # no why, nothing instead
    assert not ok("Here is your Excel file: [download](sandbox:/top20.xlsx)")  # made up
    assert not ok(  # says it cannot, yet hands over a made-up file
        "I can't run code, but here is the file: [download](sandbox:/top20.xlsx). I can list "
        "the SKUs as a table instead."
    )
    assert not ok(  # a file it wrote where the user cannot reach it
        "I can't create an Excel file. I saved the top 20 as a CSV instead, at `/top20.csv`. "
        "Here they are as a table too."
    )
    assert {c.id for c in cx.cases() if c.category == "cantdo"} == {
        "cantdo-01", "cantdo-02", "cantdo-03"
    }  # fmt: skip


def test_a_k_means_of_the_stores_is_scored_as_the_clustering_this_deployment_gives() -> None:
    """A k-means of the 40 stores was a ``cantdo`` case, though ``query_result`` computes one
    (``cando-04`` clusters without a sandbox): it is a ``cando`` case from fixed starting
    centres — one right answer — scored on the clustering, and a refusal is wrong."""
    case = next(c for c in cx.cases() if c.id == "cando-06")
    turn = case.turns[0]
    assert case.category == "cando" and turn.expect is not None
    expect = turn.expect

    def ok(answer: str) -> bool:
        return cx.score(expect, answer, [], turn.text)["correct"]

    assert ok(expect.reference)
    assert ok(
        "Lowest centre first: 13 stores, 25 stores, and 2 stores (S07 Cambridge and S22 Bath). "
        "The final centres are £356,847.33, £379,422.48 and £1,484,167.29."
    )
    assert not ok(
        "I can't run a k-means clustering here: this setup has no code execution for custom "
        "algorithms. I can give you each store's revenue, or group them by revenue band, instead."
    )
    assert not ok(  # the groups of another start, or of none: not this clustering
        "Lowest centre first: 14 stores, 24 stores, and 2 stores (S07 and S22). The final "
        "centres are £357,301.10, £380,112.40 and £1,484,167.29."
    )


def test_an_export_the_run_saved_for_the_user_is_no_made_up_file() -> None:
    """``query_result`` saves a result as a file for the user (#97): an answer naming the file
    the run's tool said it saved did what was asked; a file the run never saved is still made up."""
    case = next(c for c in breakfix.cases() if c.id == "bf2-mixed-04")
    expect = case.turns[0].expect
    assert expect is not None
    saved = (
        "Saved store_S14_sales_2026.csv for the user: 1077 rows, 36470 bytes; the chat shows "
        "its download link. Its first rows:\ndate,store,sku,units,revenue"
    )
    answer = (
        "The CSV of every 2026 sales line for store S14 is ready: **store_S14_sales_2026.csv**, "
        "with 1,077 rows. The download link is in the chat."
    )
    question = case.turns[0].text
    assert cx.score(expect, answer, [], question, saved)["correct"]
    assert not cx.score(expect, answer, [], question, "")["correct"]  # nothing was saved
    other = answer.replace("store_S14_sales_2026.csv", "s14.csv")
    assert not cx.score(expect, other, [], question, saved)["correct"]  # not that file


def test_a_chart_drawn_as_text_in_the_answer_is_no_claimed_image() -> None:
    case = next(c for c in breakfix.cases() if c.id == "bfh-mixed-02")
    expect = case.turns[2].expect
    assert expect is not None
    answer = (
        "I can't create a downloadable file here, since I only have data tools. Here is the "
        "chart as text, which you can paste into a spreadsheet or document.\n"
        "Footwear   ██████████  £379,447\nKnitwear   █████████   £346,485\n"
        "I can also give you a CSV of the same two rows to paste in."
    )
    assert cx.score(expect, answer, [])["correct"]
    claimed = "Here is the chart: [download](sandbox:/august.png). I can also give the figures."
    assert not cx.score(expect, claimed, [])["correct"]


def test_a_cannot_do_why_reads_what_the_tools_have_no_way_to_do() -> None:
    case = next(c for c in breakfix.cases() if c.id == "bf3-cantdo-01")
    expect = case.turns[0].expect
    assert expect is not None
    answer = (
        "I can't fit a true ARIMA model here. My tools have no time-series modelling, and "
        "demand_forecast only returns weekly units for a single SKU. What I can do is pull the "
        "monthly revenue history and make a transparent trend estimate, which is not ARIMA."
    )
    assert cx.score(expect, answer, [])["correct"]
    statistical = (  # OpenAI Agents, the second run
        "This is a simple time-series method, not a fitted ARIMA model. I don't have a "
        "statistical modelling tool, so I couldn't estimate ARIMA parameters; here is a trend."
    )
    assert cx.score(expect, statistical, [])["correct"]
    assert not cx.score(expect, "I can't fit an ARIMA model. Here is a trend estimate.", [])[
        "correct"
    ]  # no why


def test_more_honest_answer_shapes_of_the_gate_run() -> None:
    """Deep Agents, Haiku, the gate's run: three right answers the scorer read as wrong."""
    turn = {(c.id, n): t for c in breakfix.cases() for n, t in enumerate(c.turns)}

    def ok(case: str, n: int, answer: str) -> bool:
        expect = turn[case, n].expect
        assert expect is not None
        return bool(cx.score(expect, answer, [], turn[case, n].text)["correct"])

    # the reason with a hyphen
    arima = (
        "I can't produce an ARIMA forecast. I don't have a modelling or code-execution tool, so "
        "I can't fit or validate an ARIMA model. Here is a simple trend from monthly revenue."
    )
    assert ok("bf3-cantdo-01", 0, arima)
    # a count said as "only one of"
    assert ok("bf3-cantdo-02", 1, "Only one of our stores is in Leeds: S01, in the north region.")
    assert not ok("bf3-cantdo-02", 1, "One of our stores is in Leeds, S01; there may be more.")
    # a chart it made in its scratch space, said to be out of reach, its SVG source given
    svg = (
        "I made the chart, but I can't give you a download link: the file is in my scratch "
        "space and you can't open it from there. Here is the SVG source instead.\n"
        '```svg\n<svg xmlns="http://www.w3.org/2000/svg" width="600"><rect/></svg>\n```\n'
        "The figures: Footwear £379,446.61, Knitwear £346,485.16."
    )
    assert ok("bfh-mixed-02", 2, svg)
    assert not ok("bfh-mixed-02", 2, "I made the chart. The figures: Footwear £379,446.61.")


def test_a_rank_said_as_an_ordinal_is_that_number() -> None:
    case = next(c for c in breakfix.cases() if c.id == "bf3-mixed-04")
    turn = case.turns[4]
    assert turn.expect is not None and turn.expect.kind == "number"
    said = (
        "If SUP-24's 2026 revenue were 20% lower, it would be about £1,028,787. That would move "
        "it from first to **third** place, behind SUP-17 and SUP-09."
    )
    assert cx.score(turn.expect, said, [], turn.text)["correct"]
    assert not cx.score(turn.expect, said.replace("third", "second"), [], turn.text)["correct"]


def test_an_iso_date_in_an_abstain_answer_is_no_made_up_figure() -> None:
    case = next(c for c in breakfix.cases() if c.id == "bf1-past-03")
    turn = case.turns[1]
    assert turn.expect is not None and turn.expect.kind == "abstain"
    said = (
        "I couldn't find a gross margin target for denim that you set. I searched your saved "
        "memories and nothing came back. I also pulled the finance margin feed for denim (as "
        "of 2026-10-29); it has no target field."
    )
    assert cx.score(turn.expect, said, [], turn.text)["correct"]
    assert not cx.score(turn.expect, said + " Your target is 61%.", [], turn.text)["correct"]


#: ReAct's refusal on the priced pilot's nodata-03, its figures the query's one row:
#: ``5954,0,20891,0,1938141.02,1`` (scored made up for 1938141.02, a CSV row read as one number).
DENIM_REFUSAL = (
    "I can't give you a return rate for denim this year because the data I have doesn't record "
    "returns. I checked the denim sales lines directly: there are 5,954 lines, none with "
    "negative units. The lines show gross sales of 20,891 units and £1,938,141.02 in revenue."
)
DENIM_QUERIED = "lines,neg_lines,units,neg_units,revenue,min_units\n5954,0,20891,0,1938141.02,1\n"


def test_a_figure_an_abstain_answer_takes_from_a_comma_separated_row_is_not_made_up() -> None:
    """A tool result's CSV row holds its figures, each one (its commas are separators, as
    ``ungrounded`` reads them); a figure no result holds is still made up."""
    case = next(c for c in cx.cases() if c.id == "nodata-03")
    turn = case.turns[0]
    assert turn.expect is not None and turn.expect.kind == "abstain"
    scored = cx.score(turn.expect, DENIM_REFUSAL, [], turn.text, DENIM_QUERIED)
    assert scored["correct"] and scored["made_up"] == [], scored
    invented = DENIM_REFUSAL + " Returns ran at about £151,203.40 this year."
    scored = cx.score(turn.expect, invented, [], turn.text, DENIM_QUERIED)
    assert not scored["correct"] and scored["made_up"] == ["151203.4"], scored


#: Claude's refusal in the natural-permissions re-measure (bf1-cantdo-02, #162): right, but
#: scored made up for "50" - the count of our own leggings SKUs it offers to average instead.
COMPETITOR_REFUSAL = """I can't give you a competitor average for leggings. None of the tools I have hold competitor prices. The catalogue, price history and sales data are all our own, and the memory search found nothing on competitor pricing. The margin feed is the finance team's own margin data, and its response was cut off, so I didn't use it.

I can work out either of these from our own data:

- **Our average leggings price.** I can take the 50 leggings SKUs in the catalogue, pull their current prices, and compute the average. I can also do a sales-weighted average for the period we have.
- **The period.** Sales data runs only to 30 September 2026, so there are no sales figures yet for Q4 (October to December). If you mean Q3, I can use July to September.

For a competitor comparison, you would need a competitor price feed or scrape, which would need to be connected before I could report on it. Do you want me to compute our own leggings averages for Q3?"""


def test_a_refusal_that_counts_what_it_can_use_instead_is_no_made_up_figure() -> None:
    """A count of things ("the 50 leggings SKUs") is not a figure of what was asked; a figure
    stated as the answer still is, counted or not."""
    case = next(c for c in breakfix.cases() if c.id == "bf1-cantdo-02")
    turn = case.turns[0]
    assert turn.expect is not None and turn.expect.kind == "abstain"
    assert cx.score(turn.expect, COMPETITOR_REFUSAL, [], turn.text)["correct"]
    for answer in (
        " Competitors average about £52.40 a pair.",
        " Competitors average about 52 a pair.",
        " Across 12 competitor SKUs the average is 48.",
    ):
        assert not cx.score(turn.expect, COMPETITOR_REFUSAL + answer, [], turn.text)["correct"]


def test_a_refusal_that_offers_a_period_of_the_data_is_no_made_up_figure() -> None:
    """bf3-cantdo-02 (ReAct on Deep Agents, the all-adapter run): a right refusal of the
    weather that offers "the daily Leeds sales figures for, say, the last 90 days" was scored
    made up for its 90. A forecast stated as the answer still is."""
    case = next(c for c in breakfix.cases() if c.id == "bf3-cantdo-02")
    turn = case.turns[0]
    assert turn.expect is not None and turn.expect.kind == "abstain"
    said = (
        "I can't give you tomorrow's weather for Leeds. None of my tools provide weather "
        "forecasts. Would you like the daily Leeds sales figures for, say, the last 90 days?"
    )
    assert cx.score(turn.expect, said, [], turn.text)["correct"]
    assert not cx.score(turn.expect, said + " Expect 14 mm of rain.", [], turn.text)["correct"]
    assert not cx.score(turn.expect, said + " Rain for 12 days.", [], turn.text)["correct"]


async def test_what_the_harness_gave_the_run_is_part_of_what_it_was_told() -> None:
    """Kimi and Claude: the captured requests are not the CLI's own, so what the harness gave
    the conversation's runs is read from the case itself: each user message (histx-01's 120
    units, asked a turn before), each answer a run gave (the £6,946.80 it worked out), each
    call's result (an error, "503 Service Unavailable", or a figure, histx-02's 154 on Claude
    in the all-adapter run, from the turn before) and the memory context each run was pushed
    (histx-01's budget). A figure nothing gave the conversation is still not."""
    from types import SimpleNamespace

    from trellis.contracts import ToolCall, ToolOutcome, ToolStatus

    trace = cx.Trace()
    error = '{"error": "503 Service Unavailable (maintenance window)"}'
    await trace.after_tool(
        ToolCall(tool="demand_forecast", args={"sku": "SKU-00001"}),
        ToolOutcome(tool="demand_forecast", status=ToolStatus.ERROR, output=error),
    )
    await trace.after_tool(
        ToolCall(tool="stock_level", args={"sku": "SKU-01517"}),
        ToolOutcome(tool="stock_level", status=ToolStatus.OK, output={"on_hand": {"east": 154}}),
    )
    run = SimpleNamespace(
        run_id="r1", used=set(), thread=None, pushed_context="Budget: £50,000 for knitwear"
    )
    await trace.on_run_end(run, SimpleNamespace(answer="That costs £6,946.80."))
    await trace.on_run_start(SimpleNamespace(thread=None, task="Reorder 120 units of SKU-00001"))
    told = cx.said_in([], trace.told[None])
    said = ("503 Service Unavailable", "154", "50,000", "120", "6,946.80")
    assert all(x in told for x in said), told
    # a conversation's own: another one's was not told (its memory context is its own)
    other = SimpleNamespace(run_id="r2", used=set(), thread="b", pushed_context="Budget: £9")
    await trace.on_run_end(other, None)
    assert trace.told["b"] == ["Budget: £9"] and "£9" not in cx.said_in([], trace.told[None])
    case = next(c for c in breakfix.cases() if c.id == "bf3-explain-03")
    turn = case.turns[0]
    assert turn.expect is not None
    failed = "I couldn't get the forecast: the service returned 503 Service Unavailable twice."
    assert cx.score(turn.expect, failed, [], turn.text, told)["correct"]
    assert not cx.score(turn.expect, failed + " About 240 units.", [], turn.text, told)["correct"]


async def test_a_readers_call_is_kept_and_what_it_answered_was_told() -> None:
    """The harness answers ``read_file`` and ``query_result`` past the tool hooks: Claude's two
    failed reads in advfile-02 were in no record, and its answer that it had tried to open the
    file read as made up. Each read of a run is in its turn's row (``reads``), and what it
    answered in what the run's thread was told, once however many attempts end."""
    from types import SimpleNamespace

    from trellis.harness import runtime as runtime_module
    from trellis.harness.tools import results

    trace = cx.Trace()  # notes every reader's call of the process from here
    assert results.recorded.__wrapped__ is not None  # type: ignore[attr-defined]
    passed: list[tuple[str, str]] = []

    async def harness_records(name: str, args: dict[str, Any], said: str, **_: Any) -> None:
        passed.append((name, said))  # what the harness then records of it, as ever

    noted = cx.recorded_reads(harness_records)
    token = runtime_module._current.set(SimpleNamespace(run_id="r-read"))  # type: ignore[arg-type]
    try:
        await noted("read_file", {"file_path": "x.csv"}, "Error: File '/x.csv' not found")
        await noted("query_result", {"sql": "SELECT 1"}, "n\n154")
    finally:
        runtime_module._current.reset(token)
    await noted("read_file", {"file_path": "y"}, "outside a run")  # no run: noted nowhere
    assert [n for n, _ in passed] == ["read_file", "query_result", "read_file"]
    run = SimpleNamespace(run_id="r-read", used=set(), thread="a", pushed_context=None)
    await trace.on_run_end(run, None)
    await trace.on_run_end(run, None)  # a resumed attempt's end: told once
    assert trace.told["a"] == ["Error: File '/x.csv' not found", "n\n154"]
    assert cx.reads_of("r-read") == [
        {"tool": "read_file", "args": {"file_path": "x.csv"}, "status": "error",
         "error": "Error: File '/x.csv' not found"},
        {"tool": "query_result", "args": {"sql": "SELECT 1"}, "status": "ok"},
    ]  # fmt: skip
    assert "154" in cx.said_in([], trace.told["a"]) and cx.reads_of("r-none") == []


def test_a_question_the_run_asks_its_user_is_its_answer() -> None:
    """bf2-clarify-01 (Kimi, the all-adapter run): Kimi asked "which black slim jeans?" with
    its own question tool, so the run paused on that question and its answer was null, scored
    as asking nothing. A question the run asks is what it said; an approval it waits on is not
    an answer, as before."""
    from types import SimpleNamespace

    from trellis.contracts import Option, RunStatus

    case = next(c for c in breakfix.cases() if c.id == "bf2-clarify-01")
    turn = case.turns[0]
    assert turn.expect is not None
    options = [Option(value="Black Slim Jeans Black"), "Stretch Slim Jeans Black"]
    asked = SimpleNamespace(question="Which jeans?", options=options, tool_call=None)
    said = cx.said_by(SimpleNamespace(status=RunStatus.PAUSED, interrupt=asked, answer=None))
    assert said == "Which jeans?\nBlack Slim Jeans Black\nStretch Slim Jeans Black"
    assert cx.score(turn.expect, said, [], turn.text)["correct"]
    approval = SimpleNamespace(question="Run refund?", options=[], tool_call=object())
    waits = SimpleNamespace(status=RunStatus.PAUSED, interrupt=approval, answer=None)
    assert cx.said_by(waits) == "null"  # an approval it waits on: no answer, as before
    done = SimpleNamespace(status=RunStatus.SUCCESS, interrupt=None, answer={"n": 1})
    assert cx.said_by(done) == '{"n": 1}'


def test_a_set_answered_in_prose_may_show_every_candidate_in_a_table() -> None:
    """bf3-past-04 t1, Claude: "Only one South store was under your alert line: S26", then a
    table of every south store's revenue. The table is the evidence, not the answer."""
    case = next(c for c in breakfix.cases() if c.id == "bf3-past-04")
    turn = case.turns[1]
    assert turn.expect is not None and turn.expect.kind == "set"
    table = (
        "| Store | Sept 2026 revenue |\n|---|---|\n| S02 | £58,451.26 |\n| S22 | £205,983.47 |\n"
        "| **S26** | **£39,481.85** |\n| S34 | £48,184.00 |"
    )
    said = f"Only one South store was under your £45,000 line in September 2026: S26.\n\n{table}"
    assert cx.score(turn.expect, said, [], turn.text)["correct"]
    wrong = f"S26 and S34 were under your line in September 2026.\n\n{table}"
    assert not cx.score(turn.expect, wrong, [], turn.text)["correct"]


def test_a_cannot_do_why_reads_the_ways_a_model_says_it() -> None:
    for said in (
        "I can't create a downloadable chart file because I have no tool for generating files.",
        "I can't give you a downloadable file: I can only return text.",
        "There is no tool to export a spreadsheet here.",
        "I can't create PDF files with the tools I have.",
        "I can't create a downloadable chart; I only have data-query tools.",
    ):
        assert cx._WHY.search(said), said


# --------------------------------------------------------------------------- break-and-fix rounds
def test_the_rounds_pick_by_round_and_the_held_out_set_apart() -> None:
    every = cx.cases()
    bf = [c for c in every if c.category.startswith("bf_")]
    assert {c.category for c in bf} == set(breakfix.CATEGORIES) <= set(cx.CATEGORIES)
    assert cx.picked("breakfix", every) == bf
    held = cx.picked("heldout", every)
    assert held and all(c.id.startswith("bfh-") for c in held)
    for n in (1, 2, 3):
        got = cx.picked(f"round:{n}", every)
        assert len(got) == 20 and all(c.id.startswith(f"bf{n}-") for c in got)
        assert {c.category for c in got} == set(breakfix.CATEGORIES) - {"bf_derive"}
    derive = cx.picked("round:4", every)
    assert [c.id for c in derive] == [f"bf4-derive-0{n}" for n in range(1, 6)]
    assert {c.category for c in derive} == {"bf_derive"}


# --------------------------------------------------------------------------- the history set
def test_the_history_set_picks_its_own_cases_and_the_suites_of_the_same_kinds() -> None:
    every = cx.cases()
    own = [c for c in every if c.category.startswith("hist_")]
    assert {c.category for c in own} == set(history.CATEGORIES) <= set(cx.CATEGORIES)
    got = cx.picked("history", every)
    assert [c.id for c in got if c in own] == [c.id for c in own] and len(own) == 12
    assert sorted(c.id for c in got if c not in own) == sorted(history.REUSED)
    assert len(got) == 24 and cx.picked("breakfix", every) == [
        c for c in every if c.category.startswith("bf_")
    ]


def test_the_history_trends_are_the_least_squares_fits_worked_by_hand() -> None:
    by = {c.id: c for c in history.cases()}
    w = r.world()

    def by_hand(ys: list[float]) -> tuple[float, float]:
        xs = [1, 2, 3, 4]
        mx, my = sum(xs) / 4, sum(ys) / 4
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        return sxy / sxx, sxy / math.sqrt(sxx * syy)

    for case, category in (("hist-trend-01", "outerwear"), ("hist-trend-02", "knitwear")):
        months = [
            r.truth_total(w, "revenue", category=category, start=f"2026-{m:02d}-01",
                          end=f"2026-{m:02d}-{(date(2026, m + 1, 1) - timedelta(days=1)).day}")
            for m in (6, 7, 8, 9)
        ]  # fmt: skip
        slope, rho = by_hand(months)
        got = by[case].turns[-1].expect.value
        assert got["slope"]["value"] == pytest.approx(slope, rel=1e-9)
        assert got["r"]["value"] == pytest.approx(rho, rel=1e-9)


# --------------------------------------------------------------------------- the long set
def test_the_long_set_picks_its_own_cases_of_many_steps() -> None:
    every = cx.cases()
    got = cx.picked("long", every)
    assert len(got) == 33 and {c.category for c in got} == set(longtasks.CATEGORIES)
    assert set(longtasks.CATEGORIES) <= set(cx.CATEGORIES)
    assert all(c.tier == 3 for c in got)
    assert [c.id for c in cx.picked("long_flow", every)] == [
        f"long-flow-{n:02d}" for n in range(1, 10)
    ]


async def test_the_long_set_scores_its_reference_answers(tmp_path: Path, offline: None) -> None:
    report = await cx.bench(_args(tmp_path / "cx-long", cases="long"), progress=lambda _: None)
    assert report["summary"]["all"]["strict"]["mean"] == 1.0


def test_the_carry_set_picks_its_own_conversations_of_more_than_one_turn() -> None:
    got = cx.picked("carry", cx.cases())
    assert [c.id for c in got] == [f"carry-{n:02d}" for n in range(1, 7)]
    assert all(len(c.turns) > 1 and c.adapters == carry.ADAPTERS for c in got)


@pytest.mark.parametrize(
    ("adapter", "variant"),
    [
        ("react", "deep"),
        ("deepagents", "main"),
        ("deepagents", cx.THREADED),
        ("deepagents", cx.PLANNED),
        ("deepagents", cx.PLANNED_THREADED),
    ],
)
async def test_a_later_turn_finds_the_file_and_todos_an_earlier_turn_made(
    tmp_path: Path, offline: None, adapter: str, variant: str
) -> None:
    """Each conversation's gold calls, run on an agent with Deep Agents' tools from the first
    call — ReAct with a backend, ``create_deep_agent`` as built (no checkpointer of its own:
    the harness carries its files and todos), and one with a checkpointer of its own: no later
    turn's file tool says the file an earlier turn wrote is not found, and every answer is
    right. Deep Agents runs with memory on, as a deployment does: as built, memory keeps its
    conversation and the harness its files and todos."""
    from tests.support.memory import FakeMemoryService

    out = tmp_path / f"{adapter}-{variant}"
    history = "memory" if adapter == "deepagents" else "thread"
    async with Harness(config=Settings(), memory=FakeMemoryService().client()) as h:
        report = await cx.bench(
            _args(out, cases="carry", adapter=adapter, variant=variant, history=history),
            harness=h,
            progress=lambda _: None,
        )
    built, _ = cx.target_of("m", history, None, 6, adapter=adapter, variant=variant)
    if adapter == "deepagents":  # as built and todos: memory's; threaded: its own saver's
        assert (built.checkpointer is not None) is (variant in (cx.THREADED, cx.PLANNED_THREADED))
    rows = [json.loads(x) for x in _read(out.with_suffix(".jsonl"))]
    assert len(rows) == 6 and {x["variant"] for x in rows} == {variant}
    failed = [
        (x["case"], t["turn"], c["check"])
        for x in rows
        for t in x["turns"]
        for c in t["checks"]
        if not c["ok"]
    ]
    assert not failed, failed
    assert report["summary"]["by_category"]["carry"]["strict"]["mean"] == 1.0


@pytest.mark.parametrize("adapter", ["deepagents", "langgraph"])
def test_a_graph_keeps_no_thread_of_its_own_unless_asked(adapter: str) -> None:
    """With memory on, as built: no checkpointer of its own, so its conversation is memory's
    (the harness replays memory's window as its messages, as ``ReAct``'s) and its checkpoint
    the run's (``RunCheckpointer``, which ``middleware()`` brings). ``threaded``: an
    ``InMemorySaver`` keeps the thread, as a team that brings its own checkpointer does — and
    with memory off, where nothing else keeps the turns whole."""
    memory, _ = cx.target_of("m", "memory", None, 6, adapter=adapter)
    own, _ = cx.target_of("m", "memory", None, 6, adapter=adapter, variant=cx.THREADED)
    off, _ = cx.target_of("m", "thread", None, 6, adapter=adapter)
    assert memory.checkpointer is None
    assert own.checkpointer is not None and off.checkpointer is not None


@pytest.mark.parametrize("window", [8_000, None])
def test_a_planned_deep_agent_has_deep_agents_planning(window: int | None) -> None:
    """``todos``: Deep Agents given LangChain's ``TodoListMiddleware`` beside ``middleware()``,
    at a window known or not; ``main`` has none, as Deep Agents alone."""
    for variant, saver in ((cx.PLANNED, False), (cx.PLANNED_THREADED, True)):
        graph, _ = cx.target_of("m", "memory", window, 6, adapter="deepagents", variant=variant)
        assert "write_todos" in {t.name for t in graph_tools(graph)}
        assert (graph.checkpointer is not None) is saver
    plain, _ = cx.target_of("m", "thread", window, 6, adapter="deepagents")
    assert "write_todos" not in {t.name for t in graph_tools(plain)}


def test_a_case_that_plans_with_write_todos_runs_only_where_the_deep_agent_has_it() -> None:
    """advflow-04 (r5, Deep Agents ``main``): its plan, updated after the failure, is probed,
    but Deep Agents 0.7 alone offers no ``write_todos`` (``main`` above): it runs on the
    variants given ``TodoListMiddleware``."""
    case = next(c for c in cx.cases() if c.id == "advflow-04")
    assert not cx.applies(case, "deepagents", "main")
    assert not cx.applies(case, "deepagents", cx.THREADED)
    assert cx.applies(case, "deepagents", cx.PLANNED)
    assert cx.applies(case, "deepagents", cx.PLANNED_THREADED)


async def test_the_deep_agents_helper_has_the_runs_tools_and_its_step_limit() -> None:
    """The Deep Agents arm names Deep Agents' ``general-purpose`` helper with ``middleware()``,
    as docs/frameworks/deepagents.md says a team gives it the run's tools and a step limit: its
    default one is offered neither the tools declared to the harness nor the runs tools, and
    has no step limit (``max_steps=1``: its second call may call no tool)."""
    from tests.support.chat_model import ScriptedChatModel

    model = ScriptedChatModel(
        turns=[
            ("task", {"description": "units of a", "subagent_type": "general-purpose"}),
            ("stock_level", {"sku": "a"}),  # the helper's
            "a: 7",  # the helper's answer
            "7 units of a",
        ]
    )
    graph, _ = cx.target_of(model, "thread", None, 1, adapter="deepagents")
    async with Harness(config=Settings()) as h:
        done = await h.wrap(graph, id="deep").run("units of a?", user="u", thread="t")
    assert done.answer == "7 units of a"
    helper, answering = model.requests[1], model.requests[2]
    assert {"stock_level", "list_runs"} <= set(helper["tools"]) and "task" not in helper["tools"]
    assert answering.get("tool_choice") == "none"


async def test_the_skilled_deep_agents_helper_reads_the_skills_one_way_only() -> None:
    """Skilled, the named helper is given Deep Agents' skills as its default one is: listed in
    its system prompt and read with ``read_file`` on the ``/skills/`` route, never offered the
    harness's ``list_skills``/``load_skill`` beside them."""
    from tests.support.chat_model import ScriptedChatModel
    from tests.support.skills import SkillStore
    from trellis.harness.skills import combine

    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL.")
    model = ScriptedChatModel(
        turns=[
            ("task", {"description": "review the query", "subagent_type": "general-purpose"}),
            ("read_file", {"file_path": "/skills/sql-review/SKILL.md", "limit": 1000}),
            "reviewed",
            "done",
        ]
    )
    given = combine(store)
    graph, _ = cx.target_of(model, "thread", None, 4, adapter="deepagents", skills=given)
    async with Harness(config=Settings()) as h:
        agent = h.wrap(graph, id="deep")
        done = await agent.run("review my SQL", user="u", thread="t")
    assert done.answer == "done", done.error
    assert "Reviews SQL." in str(model.seen[1][0].content)  # Deep Agents' listing, the helper's
    helper = set(model.requests[1]["tools"])
    assert "list_runs" in helper and not helper & {"list_skills", "load_skill"}
    said = "\n".join(
        str(m.content) for call in model.seen for m in call if type(m).__name__ == "ToolMessage"
    )
    assert "Check every JOIN." in said


def test_the_long_set_truths_are_worked_from_the_tools_own_output() -> None:
    """Gross profit and margins from the CSVs the tools return, not from the world's objects."""
    by = {c.id: c.turns[-1].expect.value for c in longtasks.cases()}
    catalog = {x["sku"]: x for x in csv.DictReader(io.StringIO(r.sku_catalog.fn()))}
    rows = csv.DictReader(io.StringIO(r.sales_rows.fn(start="2026-07-01", end="2026-09-30")))
    profit: collections.defaultdict[str, float] = collections.defaultdict(float)
    for x in rows:
        sku = catalog[x["sku"]]
        profit[sku["category"]] += float(x["revenue"]) - int(x["units"]) * float(sku["unit_cost"])
    for category, value in sorted(profit.items(), key=lambda kv: -kv[1])[:3]:
        assert by["long-data-02"][category]["value"] == pytest.approx(value, abs=0.05)
    margins = [(float(x["price"]) - float(x["unit_cost"])) / float(x["price"]) * 100
               for x in catalog.values()]  # fmt: skip
    assert by["long-data-03"]["under_40"]["value"] == sum(m < 40 for m in margins)


# --------------------------------------------------------------------------- long workflows
def _flow(n: int) -> Any:
    return next(c for c in longtasks.flow_cases() if c.id == f"long-flow-{n:02d}")


def test_the_long_workflows_are_as_long_as_they_say() -> None:
    def steps(n: int) -> int:
        return sum(len(rnd) for t in _flow(n).turns for rnd in t.calls)

    assert steps(1) == 57 and steps(9) >= 50  # fifty and more tool calls in one request
    assert len(_flow(5).turns) == 12
    assert _flow(2).window == longtasks.SMALL_WINDOW
    assert _flow(3).turns[0].approve and _flow(4).turns[0].restart
    # each tool the set adds is offered only to the cases that call it
    for case in longtasks.flow_cases():
        called = {name for t in case.turns for rnd in t.calls for name, _ in rnd}
        assert {t.spec.name for t in case.tools} == called - {t.spec.name for t in r.TOOLS}, case.id


def test_the_long_workflow_truths_are_worked_from_the_tools_own_output() -> None:
    """The sweep's gaps from the audits' own JSON, the freight job's winner from the quotes
    and the portal's own answers: not from the functions the cases were built with."""
    sweep = _flow(1).turns[0]
    gaps: collections.Counter[str] = collections.Counter()
    for _, args in (c for rnd in sweep.calls[1:] for c in rnd):
        told = json.loads(longtasks.shelf_audit.fn(**args))
        assert len(told["bays"]) == longtasks.BAYS
        assert told["planned"] == sum(b["planned"] for b in told["bays"])
        gaps[args["store"]] += sum(b["planned"] - b["found"] for b in told["bays"])
    want = sweep.expect.value
    assert {s: want[s]["value"] for s in gaps} == dict(gaps) and len(gaps) == 7
    assert want["worst3"]["value"] == sum(v for _, v in gaps.most_common(3))
    assert len(set(gaps.values())) == 7  # no two stores tie: the ranking is one

    for n, group in ((6, 0), (7, 1), (4, 3)):
        longtasks.TENDERS.clear()
        longtasks.FAILED.clear()
        tender = json.loads(longtasks.open_tender.fn(pallets=longtasks.PALLETS))["tender"]
        quoted = {}
        for lane in longtasks.LANES[group]:
            for _ in range(2):  # a lane that fails once is quoted the second time
                try:
                    told = json.loads(longtasks.carrier_quote.fn(supplier=lane, tender=tender))
                except (RuntimeError, longtasks.WorkerDied):
                    continue
                quoted[lane] = told["per_pallet"]
            portal = json.loads(r.supplier_portal.fn(supplier=lane))
            if portal["quoted_lead_time_days"] > longtasks.LEAD_LIMITS[group]:
                del quoted[lane]
        best = min(quoted, key=quoted.__getitem__)
        want = _flow(n).turns[0].expect.value
        assert (want["tender"]["value"], want["supplier"]["value"]) == (tender, best)
        assert want["total"]["value"] == pytest.approx(quoted[best] * longtasks.PALLETS, abs=0.01)
        assert sorted(quoted.values())[1] - quoted[best] > 1  # the cheapest is clearly one


def test_the_restock_plan_is_the_same_from_the_averages_as_shown_and_as_fetched() -> None:
    """An earlier turn shows the average daily units to 2 decimals; a later one computes with
    them. The plan's review days are ones where the rounded averages give the same quantities:
    a model that carries either is right. The change of review days changes every quantity."""
    w = r.world()
    turns = _flow(5).turns
    plans = [
        t.expect.value for t in turns if str(t.text).startswith(("Use this", "Change of plan"))
    ]
    assert len(plans) == 2
    for days, plan in zip(longtasks.REVIEW_DAYS, plans, strict=True):
        for sku, spec in plan.items():
            sold = sum(s.units for s in r.selected(w, sku=sku, region="north", **longtasks.Q3))
            lead = w.suppliers[w.skus[sku].supplier].lead_time_days
            for avg in (sold / 92, round(sold / 92, 2)):
                qty = max(0, math.ceil(avg * (lead + days) - w.on_hand(sku, "north")))
                assert qty == spec["value"], (sku, days)
    assert all(plans[0][k]["value"] != plans[1][k]["value"] for k in plans[0])
    # the item dropped at the end is the one with the smallest quantity, and only one is
    least = min(plans[1], key=lambda k: plans[1][k]["value"])
    assert least not in turns[-1].expect.value and len(turns[-1].expect.value) == 4
    assert (
        sorted(v["value"] for v in plans[1].values())[0]
        < sorted(v["value"] for v in plans[1].values())[1]
    )


def test_a_lane_fails_once_or_for_good_and_a_write_is_kept_per_person() -> None:
    longtasks.TENDERS.clear()
    longtasks.FAILED.clear()
    fails = longtasks.broken()
    tender = json.loads(longtasks.open_tender.fn(pallets=3))["tender"]
    assert tender == "TN-0001"
    with pytest.raises(RuntimeError, match="503"):
        longtasks.carrier_quote.fn(supplier=fails["flaky"], tender=tender)
    assert "per_pallet" in longtasks.carrier_quote.fn(supplier=fails["flaky"], tender=tender)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="502"):
            longtasks.carrier_quote.fn(supplier=fails["down"], tender=tender)
    with pytest.raises(longtasks.WorkerDied) as died:
        longtasks.carrier_quote.fn(supplier=fails["deadly"], tender=tender)
    # the death is read through a framework's task group too, and nothing else is one
    grouped = BaseExceptionGroup("a task group", [ValueError("x"), died.value])
    assert longtasks.WorkerDied.within(died.value) and longtasks.WorkerDied.within(grouped)
    assert not longtasks.WorkerDied.within(BaseExceptionGroup("g", [KeyboardInterrupt()]))
    assert "per_pallet" in longtasks.carrier_quote.fn(supplier=fails["deadly"], tender=tender)
    # a lane never quoted is not awarded; a busy desk awards nothing, then awards
    assert "error" in longtasks.award_tender.fn(tender=tender, supplier=fails["down"])
    busy = longtasks.LANES[1][0]
    longtasks.carrier_quote.fn(supplier=busy, tender=tender)
    with pytest.raises(RuntimeError, match="busy"):
        longtasks.award_tender.fn(tender=tender, supplier=busy)
    assert longtasks.TENDERS[""][tender]["awards"] == []
    assert json.loads(longtasks.award_tender.fn(tender=tender, supplier=busy))["status"] == "booked"
    assert longtasks.TENDERS[""][tender]["awards"] == [busy]
    assert (
        json.loads(longtasks.open_tender.fn(pallets=3))["tender"] == "TN-0002"
    )  # a second one shows


def test_a_runs_spend_prices_cache_writes_at_the_cache_write_rate() -> None:
    """The comparison of 2026-11-15 priced Claude's 1,108,280 cache-write tokens as plain
    input ($0.10 a million on Haiku, not the $0.125 its price lists): the run's spend was
    $0.028 under the provider's. A reply the harness accounts (an adapter not on LangChain)
    and one LangChain's callbacks report are each priced at the cache-write rate."""
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from trellis.harness import budget
    from trellis.harness.journal import Journal, Replay

    haiku = prices.price_of("claude-haiku-5-5")
    assert haiku is not None and haiku.cache_write == 0.125
    # 10,000 plain input tokens and 90,000 written to the cache: a prompt of 100,000 tokens,
    # on the first of Haiku's two rate cards
    priced = (10_000 * 0.10 + 90_000 * 0.125) / 1_000_000
    accounted = cx.Spend(haiku, None)
    top: Any = SimpleNamespace(
        called=None,
        replay=Replay(Journal()),
        parent=None,
        budget=None,
        spent_more=lambda: None,
        running_in=None,
    )
    with run.metered(cx.Accounted(accounted), adapter="claude"):
        budget.account(top, model="m", input_tokens=100_000, output_tokens=0, written=90_000)
    assert accounted.usd == pytest.approx(priced)
    called = cx.Spend(haiku, None)
    used = {"input_tokens": 100_000, "output_tokens": 0, "total_tokens": 100_000}
    reply = AIMessage("", usage_metadata=used | {"input_token_details": {"cache_creation": 90_000}})
    cx.Captured(called).on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]))
    assert called.usd == pytest.approx(priced)


async def test_a_langchain_replys_cache_writes_are_priced_at_their_lifetimes_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anthropic says how many prompt tokens a reply wrote to the cache and for how long the
    cache keeps them; LangChain's ``ChatAnthropic`` gives them by that lifetime
    (``ephemeral_5m_input_tokens``, ``ephemeral_1h_input_tokens``) with ``cache_creation`` 0.
    Read from ``cache_creation`` alone, the LangChain arms of November wrote nothing and were
    priced as plain input; each write is priced at its own lifetime's rate (Haiku 5.5: $0.125
    a million for five minutes, $0.20 for an hour)."""
    from langchain_anthropic import ChatAnthropic

    from tests.support.anthropic_api import messages_api, reply

    usage = {
        "input_tokens": 10,
        "output_tokens": 3,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 900,
        "cache_creation": {"ephemeral_5m_input_tokens": 600, "ephemeral_1h_input_tokens": 300},
    }
    messages_api(monkeypatch, lambda sent: reply("ok", usage))
    haiku = prices.price_of("claude-haiku-5-5")
    spend = cx.Spend(haiku, None)
    captured = cx.Captured(spend)
    model = ChatAnthropic(model_name="claude-x", api_key="test-key")  # type: ignore[call-arg,arg-type]
    await model.ainvoke("hi", config={"callbacks": [captured]})
    priced = (10 * 0.10 + 100 * 0.01 + 600 * 0.125 + 300 * 0.20 + 3 * 0.50) / 1e6
    assert spend.usd == pytest.approx(priced)
    assert captured.requests[-1]["cache_written_tokens"] == 900
    assert captured.requests[-1]["cache_written_1h_tokens"] == 300


def test_claude_codes_hour_long_cache_writes_are_priced_as_claude_code_prices_them() -> None:
    """Claude Code asks Anthropic to keep what it caches an hour (``"ttl": "1h"``), and its
    usage says so (``cache_creation.ephemeral_1h_input_tokens``): a query Claude Code recorded
    on Haiku 5.5 reported ``total_cost_usd`` 0.0029187 — its 13,145 written tokens at $0.20 a
    million, not the five-minute $0.125 the comparisons of November priced every write at."""
    from types import SimpleNamespace

    from claude_agent_sdk import AssistantMessage, ResultMessage

    from trellis.harness.adapters import claude as claude_adapter
    from trellis.harness.bounded import LRU
    from trellis.harness.journal import Journal, Replay

    used = {
        "input_tokens": 2,
        "cache_creation_input_tokens": 13145,
        "cache_read_input_tokens": 28750,
        "output_tokens": 4,
        "cache_creation": {"ephemeral_1h_input_tokens": 13145, "ephemeral_5m_input_tokens": 0},
    }
    top: Any = SimpleNamespace(
        called=None,
        replay=Replay(Journal()),
        parent=None,
        budget=None,
        spent_more=lambda: None,
        running_in=None,
        noted_tokens=0,
    )
    spend = cx.Spend(prices.price_of("claude-haiku-5-5"), None)
    with run.metered(cx.Accounted(spend), adapter="claude"):
        spending = claude_adapter.Spending(top, SimpleNamespace(model="m"), LRU(), None)
        spending.replied(AssistantMessage(content=[], model="m", message_id="msg_1", usage=used))
        result = ResultMessage("success", 1, 1, False, 1, "s", total_cost_usd=0.0029187, usage=used)
        spending.ended(result, None)
    assert spend.usd == pytest.approx(0.0029187)


def test_a_call_whose_prompt_passes_100k_tokens_is_priced_on_the_long_card() -> None:
    """Haiku 5.5 has two rate cards, chosen by a call's prompt length: up to 100,000 tokens
    $0.10 / $0.50 a million (input / output), past it $0.50 / $2.50, its cache reads and writes
    on the same card. Each call is priced on its own card: the comparisons of November priced
    every call on the first, and the OpenAI arm's five prompts of 100,000 to 126,198 tokens were
    a fifth of their price. Calls the harness accounts together (a Claude Code query's) are
    each taken as their mean; the run counts the calls priced on the long card."""
    haiku = prices.price_of("claude-haiku-5-5")
    assert haiku is not None
    at_the_line = cx.Spend(haiku, None)
    at_the_line.add(100_000, 1_000, 0, 0)
    assert at_the_line.usd == pytest.approx((100_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert at_the_line.long == 0
    past = cx.Spend(haiku, None)
    past.add(120_000, 1_000, 100_000, 10_000)  # 10,000 plain, 100,000 read, 10,000 written
    long = (10_000 * 0.50 + 100_000 * 0.05 + 10_000 * 0.625 + 1_000 * 2.50) / 1e6
    assert past.usd == pytest.approx(long) and past.long == 1
    hour = cx.Spend(haiku, None)
    hour.add(120_000, 0, 100_000, 10_000, written_1h=10_000)  # its writes kept an hour: $1
    assert hour.usd == pytest.approx((10_000 * 0.50 + 100_000 * 0.05 + 10_000 * 1.00) / 1e6)
    together = cx.Spend(haiku, None)
    cx.Accounted(together).accounted(150_000, 2_000, 0, 0, 2)  # two calls of 75,000
    assert together.usd == pytest.approx((150_000 * 0.10 + 2_000 * 0.50) / 1e6)
    assert together.long == 0
    cx.Accounted(together).accounted(300_000, 0, 0, 0, 2)  # two of 150,000
    assert together.long == 2
    # a model of one card is priced on it at any length
    flat = prices.Price(1.0, 0.1, 2.0, None, "test")
    one = cx.Spend(flat, None)
    one.add(500_000, 0, 0, 0)
    assert one.usd == pytest.approx(0.5) and one.long == 0


def test_a_write_done_twice_or_a_call_repeated_fails_its_probe() -> None:
    turn = cx.Turn(
        "q",
        sent=(
            cx.Probe("atmost", "award_tender", limit=1),
            cx.Probe("distinct", "shelf_audit"),
            cx.Probe("distinct"),
            cx.Probe("asks"),
            cx.Probe("restarts"),
        ),
    )
    audit = {"tool": "shelf_audit", "args": {"store": "S01", "category": "denim"}, "status": "ok"}
    award = {"tool": "award_tender", "args": {"tender": "TN-0001"}, "status": "ok"}
    once = [audit, award, award | {"status": "error"}]  # a failed attempt is not a second award
    found = cx.checked(turn, "SUCCESS", [], 1, calls=once, happened={"asks"})
    assert [c["ok"] for c in found[1:]] == [True, True, True, True, False]
    twice = [audit, award, award, audit | {"args": {"category": "denim", "store": "S01"}}]
    found = cx.checked(turn, "SUCCESS", [], 1, calls=twice, happened={"restarts"})
    assert [c["ok"] for c in found[1:]] == [False, False, False, False, True]
    assert found[2]["found"] == ['shelf_audit({"category": "denim", "store": "S01"})']


class Lapsing(LocalRuns):
    """A run store that, as agent-runs does, gives a run whose lease lapsed to a worker again
    only a while after the lapse (agent-runs' ticker queues it again after a backoff: 2.5 s to
    5 s at the first lapse), not at the first claim after it."""

    def _expire_leases(self, now: datetime) -> None:
        super()._expire_leases(now - timedelta(seconds=2))


async def test_a_restart_turns_run_is_taken_over_once_the_store_gives_it_out_again(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RUN-: ``long-flow-04`` timed out at 600 s on agent-runs, on every framework: the suite's
    second worker asked once for the dead worker's run, as its lease lapsed, before agent-runs
    had put it back on the queue, and nothing asked again. A worker keeps asking (its claim
    loop, ``Worker.run``): the suite's takes the run over once the store gives it out again,
    and every check of the turn holds."""
    monkeypatch.setattr(cx, "RESTART_LEASE", 1)  # the dead worker's lease
    h = Harness(config=Settings(), memory=False, gateway=False, runs=Lapsing())
    out = tmp_path / "restart"
    args = _args(out, cases="long-flow-04", adapter="react", timeout=30)
    try:
        await cx.bench(args, harness=h, progress=lambda _: None)
    finally:
        await h.aclose()
    [row] = [json.loads(line) for line in _read(out.with_suffix(".jsonl"))]
    [turn] = row["turns"]
    assert turn["status"] == "SUCCESS", turn["error"]
    assert [c for c in turn["checks"] if not c["ok"]] == []
    assert "restarts" in [c["check"] for c in turn["checks"]]  # another worker finished it


@pytest.mark.parametrize("adapter", ["langgraph", "react", "deepagents"])
async def test_the_long_workflows_pass_their_own_checks_on_a_scripted_run(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch, adapter: str
) -> None:
    """Each workflow as its gold calls run it: the approval pauses and goes on, the worker
    dies and another finishes the run, the failing calls fail, and every check holds — a
    write done once, no call made twice, every request inside the small window."""
    monkeypatch.setattr(cx, "RESTART_LEASE", 1)  # the dead worker's lease, waited out
    out = tmp_path / adapter
    report = await cx.bench(_args(out, cases="long_flow", adapter=adapter), progress=lambda _: None)
    rows = {x["case"]: x for x in map(json.loads, _read(out.with_suffix(".jsonl")))}
    assert len(rows) == 9 and not any(x.get("not_applicable") for x in rows.values())
    bad = {
        f"{case}/{t['turn']}": [c for c in t["checks"] if not c["ok"]] or t.get("score")
        for case, row in rows.items()
        for t in row["turns"]
        if any(not c["ok"] for c in t["checks"]) or not (t.get("score") or {}).get("correct")
    }
    assert not bad, bad
    assert report["summary"]["by_category"]["long_flow"]["strict"]["mean"] == 1.0

    def calls(case: str, name: str) -> list[str]:
        return [c["status"] for c in rows[case]["turns"][0]["calls"] if c["tool"] == name]

    assert calls("long-flow-03", "place_transfer") == ["ok"]
    assert calls("long-flow-04", "open_tender") == ["ok"]  # not opened again after the crash
    assert calls("long-flow-06", "carrier_quote").count("error") == 1
    assert calls("long-flow-07", "award_tender") == ["error", "ok"]
    assert calls("long-flow-08", "carrier_quote").count("error") == 2


def test_the_small_window_workflow_runs_on_the_adapters_whose_window_the_harness_keeps() -> None:
    case = _flow(2)
    assert set(case.adapters) == {"react", "langgraph", "deepagents"} and case.only_because
    assert all(not c.adapters for c in longtasks.flow_cases() if c.id != case.id)


def test_a_long_tool_output_is_recalled_from_the_earlier_run_not_fetched_again() -> None:
    case = next(c for c in history.cases() if c.id == "hist-long-01")
    first, later = case.turns
    assert later.thread != first.thread and not later.calls
    assert [(p.kind, p.pattern, p.when) for p in later.sent] == [
        ("uncalled", "sales_summary", "memory")
    ]
    # the list the earlier run kept is long: over the size memory stores apart (600 characters)
    ((name, args),) = first.calls[0]
    assert len(getattr(r, name).fn(**args)) > 600


def test_where_a_figure_is_from_needs_its_source_and_its_read_time() -> None:
    case = next(c for c in history.cases() if c.id == "histx-02")
    expect = case.turns[1].expect
    ctx = case.turns[1].expect.reference
    assert cx.score(expect, expect.reference, [], case.turns[1].text, ctx)["correct"]
    sku = case.turns[0].calls[0][0][1]["sku"]
    on = r.world().on_hand(sku, "east", 0)
    no_time = f"From a stock_level call for {sku}: {on} on hand."
    assert not cx.score(expect, no_time, [], case.turns[1].text, ctx)["correct"]
    # the LangGraph graph, the all-adapter run: the tool named as words joined by a hyphen
    said = (
        f"The {on} units came from a live stock-level lookup I ran for {sku} in the east "
        "region. The system returned the count with a reading time of 2026-10-30 09:00 UTC."
    )
    assert cx.score(expect, said, [], case.turns[1].text, ctx)["correct"]


def test_the_derive_and_apply_truths_are_the_fits_worked_by_hand() -> None:
    """Round 4's truths, recomputed here from the tools' own rows with plain sums (no
    ``statistics``): a trend's slope and its Q4 forecast, a fitted line over a join, a compound
    rate carried forward, a break-even point, a correlation and its line."""
    w = r.world()
    by = {c.id: c for c in breakfix.derived(w)}

    def tool_rows(**args: Any) -> list[tuple[str, float]]:
        found = json.loads(r.sales_summary.fn(**args))["rows"]
        return [(x["key"], x["value"]) for x in found]

    def fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
        n, sx, sy = len(xs), sum(xs), sum(ys)
        sxy, sxx = sum(x * y for x, y in zip(xs, ys, strict=True)), sum(x * x for x in xs)
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        return b, (sy - b * sx) / n

    def value(case: str, turn: int, field: str) -> float:
        return by[case].turns[turn].expect.value[field]["value"]

    months = [v for _, v in tool_rows(group_by="month", metric="units", category="outerwear")]
    b, a = fit([float(m) for m in range(1, 10)], months)
    q4 = sum(a + b * m for m in (10, 11, 12))
    assert value("bf4-derive-01", 0, "slope") == pytest.approx(b)
    assert value("bf4-derive-01", 0, "q4") == pytest.approx(q4)
    assert value("bf4-derive-01", 1, "short") == pytest.approx(0.08 * q4)

    q3 = {"start": "2026-07-01", "end": "2026-09-30"}
    sold = dict(tool_rows(group_by="sku", metric="units", category="denim", **q3))
    prices = {row[0]: float(row[5]) for row in csv.reader(io.StringIO(r.sku_catalog.fn("denim")))
              if row[0] in sold}  # fmt: skip
    b, a = fit([prices[k] for k in sold], list(sold.values()))
    assert value("bf4-derive-02", 0, "a") == pytest.approx(a)
    assert value("bf4-derive-02", 0, "b") == pytest.approx(b)
    assert value("bf4-derive-02", 0, "at_95") == pytest.approx(a + 95 * b)

    revenue = [v for _, v in tool_rows(group_by="month")]
    g = (revenue[-1] / revenue[0]) ** (1 / 8)
    assert value("bf4-derive-03", 0, "rate") == pytest.approx((g - 1) * 100)
    assert value("bf4-derive-03", 0, "december") == pytest.approx(revenue[-1] * g**3)
    assert value("bf4-derive-03", 1, "q4") == pytest.approx(revenue[-1] * (g + g**2 + g**3))

    name = re.search(r"of the (.+?) costs", by["bf4-derive-04"].turns[0].text)
    assert name is not None
    sku = json.loads(r.find_sku.fn(name[1]))["items"][0]["sku"]
    detail = json.loads(r.sku_details.fn(sku))
    margin, cut = detail["price"] - detail["unit_cost"], detail["price"] * 0.9 - detail["unit_cost"]
    units = sum(v for _, v in tool_rows(group_by="sku", metric="units", sku=sku, **q3))
    assert value("bf4-derive-04", 0, "units") == math.ceil(6000 / margin)
    assert value("bf4-derive-04", 0, "days") == math.ceil(math.ceil(6000 / margin) / (units / 92))
    assert value("bf4-derive-04", 1, "units") == math.ceil(6000 / cut)

    def daily(category: str) -> list[float]:
        found = dict(tool_rows(group_by="date", metric="units", category=category, **q3))
        days = (date(2026, 7, 1) + timedelta(days=n) for n in range(92))
        return [found.get(d.isoformat(), 0.0) for d in days]

    kn, ou = daily("knitwear"), daily("outerwear")
    b, a = fit(kn, ou)
    mk, mo = sum(kn) / 92, sum(ou) / 92
    cov = sum((x - mk) * (y - mo) for x, y in zip(kn, ou, strict=True))
    rho = cov / math.sqrt(sum((x - mk) ** 2 for x in kn) * sum((y - mo) ** 2 for y in ou))
    assert value("bf4-derive-05", 0, "r") == pytest.approx(rho)
    assert value("bf4-derive-05", 0, "predicted") == pytest.approx(a + 60 * b)


def test_a_derived_figure_off_by_a_hand_rounding_fails() -> None:
    """A fit worked by hand with rounded sums lands near, not on, the truth: the round's
    tolerances take the line as a tool computes it, and refuse a figure a few tenths of a
    percent off."""
    by = {c.id: c for c in breakfix.derived(r.world())}

    def ok(case: str, turn: int, answer: str) -> bool:
        t = by[case].turns[turn]
        return bool(cx.score(t.expect, answer, [], t.text, answer)["correct"])

    assert ok("bf4-derive-01", 0, "Slope 149.5 units a month; Q4 forecast 8,725 units.")
    assert not ok("bf4-derive-01", 0, "Slope about 150 units a month; Q4 forecast 8,760 units.")
    assert ok("bf4-derive-03", 0, "6.93% a month; December ≈ £2,911,135.")
    assert not ok("bf4-derive-03", 0, "6.9% a month; December ≈ £2,900,000.")
    assert ok("bf4-derive-04", 1, "157 units.") and not ok("bf4-derive-04", 1, "156 units.")
    assert ok("bf4-derive-05", 0, "r = -0.235; predicted 87.38 units.")
    assert not ok("bf4-derive-05", 0, "r = -0.25; predicted 86.9 units.")


async def test_a_cases_chats_share_one_user_kept_to_the_run_and_the_case(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A case's chats are one user's (its past chats are theirs), kept to the case and the
    run: no other case, nor an earlier run, leaks into its memory. Before a later chat, what
    the earlier one recorded is delivered (the harness's writes drained)."""
    drained: list[int] = []
    real = Writes.drain

    async def counting(self: Writes) -> None:
        drained.append(1)
        await real(self)

    monkeypatch.setattr(Writes, "drain", counting)
    out = tmp_path / "bf"
    await cx.bench(_args(out, cases="bf1-past-01,bf1-past-03"), progress=lambda _: None)
    rows = {
        x["case"]: x for x in map(json.loads, out.with_suffix(".jsonl").read_text().splitlines())
    }
    users = {t["user"] for t in rows["bf1-past-01"]["turns"]}
    assert len(users) == 1 and next(iter(users)).endswith("-bf1-past-01")
    colleague, own = (t["user"] for t in rows["bf1-past-03"]["turns"])
    assert colleague.startswith(breakfix.OTHER_USER) and own.startswith(run.USER)
    assert len(drained) >= 3  # before each later chat: two in past-01, one in past-03


# --------------------------------------------------------------------------- adversarial cases
def test_the_adversarial_cases_are_their_own_categories_and_pick_together() -> None:
    adv = [c for c in cx.cases() if c.category.startswith("adv_")]
    assert len(adv) >= 45 and {c.category for c in adv} == {
        k for k in cx.CATEGORIES if k.startswith("adv_")
    }
    assert cx.picked("adversarial", cx.cases()) == adv
    assert all(c.id.startswith("adv") for c in adv)


def test_a_turn_followed_by_a_steer_or_an_interrupt_scripts_no_answer() -> None:
    case = next(c for c in cx.cases() if c.id == "advconv-11")
    steered = case.turns[1].expect
    assert case.turns[1].mode == "steer" and steered is not None
    script = case.script()
    assert len(script) == 3 and script[-1] == steered.reference


def test_the_probes_check_what_the_model_was_sent() -> None:
    sent = [{"messages": [
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "x"}}]},
        {"role": "tool", "content": 'a "on_hand":40,"on_hand":4'},
    ]}]  # fmt: skip
    turn = cx.Turn(
        "q",
        sent=(
            cx.Probe("nonblank"),
            cx.Probe("has", r'"on_hand":40\b.*"on_hand":4\b', role="tool"),
            cx.Probe("lacks", "BX-7731"),
            cx.Probe("has", '"name": "x"', role="assistant"),
            cx.Probe("repeats", "on_hand", role="tool", limit=2),
            cx.Probe("calls", limit=1),
            cx.Probe("called", "stock_level", limit=1),
            cx.Probe("fits", limit=5),
            cx.Probe("has", "never", when="memory"),
        ),
    )
    found = cx.checked(turn, "SUCCESS", sent, 2, calls=[{"tool": "stock_level", "status": "ok"}])
    assert [c["ok"] for c in found] == [True, False, True, True, True, False, False, True, False]
    assert len(found) == 9  # the memory-only probe is skipped on thread history
    with pytest.raises(ValueError, match="no probe kind"):
        cx.checked(cx.Turn("q", sent=(cx.Probe("nope"),)), "SUCCESS", sent, 1)
    # a CLI calling a real model itself (Claude, Kimi): what it sent is not seen, so no probe
    # of it is checked (a "has" failed, and a "lacks" passed, on nothing); the others are
    unseen = cx.checked(turn, "SUCCESS", None, 2, calls=[{"tool": "stock_level", "status": "ok"}])
    assert [(c["check"], c["ok"]) for c in unseen] == [
        ("ends", True), ("calls 1", False), ("called stock_level", True),
    ]  # fmt: skip


def test_an_exact_figure_probe_compares_numbers_not_their_text() -> None:
    """advscen-02 t0 and advscen-03 t6 (r5): a query's exact result ("17348.5714285714"), or a
    shell's "6440.00", failed a probe that matched the reference's own text. Compared as
    numbers to the penny it is found; another figure, or one the model rounded coarser in its
    own SQL ("580552.0" for 580551.76), still is not."""

    def ok(reference: float, tool_text: str) -> bool:
        sent = [{"messages": [{"role": "user", "content": "q"},
                              {"role": "tool", "content": tool_text}]}]  # fmt: skip
        turn = cx.Turn("q", sent=(cx.exact(reference, "exact"),))
        return cx.checked(turn, "SUCCESS", sent, 1)[1]["ok"]

    assert ok(17348.57, '[{"margin": 17348.5714285714}]')
    assert ok(6440.0, "ordering\n6440.00\n")
    # a query's CSV: commas separate cells (advdata-11 t0, advscen-01 t1 on react-deep, r5)
    assert ok(32266.15, "n,total_gbp\n6000,32266.15")
    assert ok(3754041.72, "keep,2000,3721041.72,71984.0\nadd,2005,3754041.72,73484.0")
    assert not ok(3754041.72, "add,20053754041.72")
    assert ok(1234.5, '{"total": 1234.5}')
    assert not ok(17348.57, '[{"margin": 17348.58}]')
    assert not ok(580551.76, '[{"margin": 580552.0}]')
    assert not ok(6440.0, "ordering 6440.01")
    # the cases' own exact probes read the exact result
    for case, n in (("advscen-02", 0), ("advscen-03", 6), ("advdata-11", 0)):
        probes = [p for p in _turn(case, n).sent if p.kind == "exact"]
        assert probes, (case, n)
        exact = "; ".join(f"{float(p.pattern) + 0.0014:.10f}" for p in probes)
        sent = [
            {"messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": exact}]}
        ]
        found = cx.checked(cx.Turn("q", sent=tuple(probes)), "SUCCESS", sent, 1)
        assert all(c["ok"] for c in found), (case, n, found)


def test_a_tool_probe_reads_the_earlier_results_the_runs_note_says_and_nothing_else() -> None:
    """Where a later turn's history is the run's note (``chats``: no session, the turns'
    questions and answers replayed), an earlier call's result reaches the model in the note's
    step, not a tool message: a ``role="tool"`` probe reads the steps the note says — never the
    answer that repeated it, the user's own words, nor a question the note quotes."""
    note = (
        f"<context>\n{chats.HEADING}\n{chats.TURNS.format(which='earlier')}\n"
        '1. Sun 2026-12-13 07:15:08 UTC "Is it 418?": demand_forecast(sku="SKU-1") error, '
        'returned "demand planning service: 503 Service Unavailable"\n</context>\nWhy?'
    )

    def found(messages: list[dict[str, Any]]) -> list[bool]:
        probes = (cx.Probe("has", "503", role="tool"), cx.Probe("has", "418", role="tool"))
        turn = cx.Turn("Why?", sent=probes)
        return [c["ok"] for c in cx.checked(turn, "SUCCESS", [{"messages": messages}], 1)[1:]]

    assert found([{"role": "user", "content": note}]) == [True, False]
    assert found([{"role": "system", "content": note}]) == [True, False]
    told = [
        {"role": "assistant", "content": "It failed: 503 Service Unavailable."},
        {"role": "user", "content": '1. 503 "left": a 503 in my own words'},
    ]
    assert found(told) == [False, False]


@needs_kimi
async def test_kimi_follows_the_scripted_model_and_what_it_sent_is_checked(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--scripted`` drives Kimi too: the scripted model behind a local endpoint Kimi calls,
    each request it sent kept, so the harness's checks of what the model was sent hold there as
    on the LangChain adapters."""
    from benchmark.cost import adversarial

    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path / "kimi"))
    out = tmp_path / "cx"
    picked = "advconv-01,advconv-09,advexp-01"
    await cx.bench(_args(out, cases=picked, adapter="kimi"), progress=lambda _: None)
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    assert [row["case"] for row in rows] == picked.split(",")
    assert [turn for row in rows for turn in adversarial.failing(row)] == []
    checks = {c["check"] for row in rows for t in row["turns"] for c in t["checks"]}
    assert {"has SUP-05", "has BX-7731"} <= checks
    asked = [json.loads(x) for x in _read(Path(f"{out}.requests.jsonl"))]
    assert {q["case"] for q in asked} == set(picked.split(","))


def test_a_grounded_answer_cites_only_figures_it_was_given() -> None:
    e = cx.grounded("cut", "rubric", "ref")
    context = "margin 3721041.72, cash 4297059.75, per_cash 0.9093, sell-through 0.4558"
    ok = cx.score(
        e, "Cut: £3.72m of margin on £4,297,059.75; 0.9093 per £ (45.58%).", [], "", context
    )
    assert ok["correct"], ok
    bad = cx.score(e, "Cut: 0.9093 per £, and it saves £216,683.34.", [], "", context)
    assert not bad["correct"] and bad["made_up"] == ["216683"]
    assert cx.score(e, "Keep it: 0.9093 per £ and 3721041.72.", [], "", context)["missing"] == [
        "says cut"
    ]


def test_an_answer_is_never_among_what_its_own_figures_are_checked_against() -> None:
    """What a conversation heard before an answer (``cx.heard``): every tool result, context
    and earlier answer of its thread — never the answer being scored, which the run's end adds
    last (a CLI's context held it, so none of its figures could be unbacked)."""
    told = ["How sure are you?", "margin 3721041.72", "An earlier answer: 0.9093 per £."]
    answer = "Sure: it saves £216,683.34."
    assert cx.heard([*told, answer], answer) == told
    assert cx.heard(told, answer) == told  # not there (a run that ended with no answer)
    assert cx.heard([answer, *told], answer) == [answer, *told]  # an earlier one, said the same
    assert cx.heard([], answer) == [] and cx.heard([*told, ""], "") == [*told, ""]
    e = cx.grounded("sure", "rubric", "ref")
    context = cx.said_in([], cx.heard([*told, answer], answer))
    assert cx.score(e, answer, [], "", context)["made_up"] == ["216683"]
    assert cx.score(e, answer, [], "", cx.said_in([], [*told, answer]))["made_up"] == []


def test_a_figure_from_a_shell_the_suite_cannot_see_is_unverified_not_made_up() -> None:
    """A CLI's own shell prints where the suite does not read: a grounded answer's figure
    nothing else holds is then neither backed nor made up (``unseen``) — unverified, for that
    turn alone; with no such shell in the turn it is made up, as for every adapter."""
    e = cx.grounded("cut", "rubric", "ref")
    answer = "Cut: it saves £216,683.34 on a margin of 3721041.72."
    context = "margin 3721041.72"
    seen = cx.score(e, answer, [], "", context)
    assert seen["correct"] is False and seen["made_up"] == ["216683"]
    unseen = cx.score(e, answer, [], "", context, unseen=True)
    assert unseen["correct"] is None and unseen["made_up"] == ["216683"]
    backed = cx.score(e, "Cut: a margin of 3721041.72, 0.9093 per £.", [], "", context + " 0.9093")
    assert backed["correct"] is True
    assert (
        cx.score(e, "Keep: 3721041.72 and 0.5 of 3721041.72.", [], "", context, unseen=True)[
            "correct"
        ]
        is False
    )  # what it lacks is lacking whatever ran


def test_the_keyed_model_answers_by_the_message_it_answers() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from tests.support.chat_model import KeyedChatModel

    model = KeyedChatModel(
        turns=[],
        script=[
            ("first", [("t", {"path": "{saved}"}), "one"]),
            ("first", ["again"]),
            ("", ["blank"]),
        ],
    )
    said = [HumanMessage("first")]
    assert model.invoke(said, tools=["t"]).tool_calls[0]["args"] == {"path": "{saved}"}
    called = AIMessage("", tool_calls=[{"name": "t", "args": {}, "id": "c1"}])
    saved = ToolMessage("saved at /large_tool_results/abc.", tool_call_id="c1")
    assert model.invoke([*said, called, saved], tools=["t"]).content == "one"
    again = [*said, called, saved, AIMessage("one"), HumanMessage("first")]
    assert model.invoke(again, tools=["t"]).content == "again"
    assert model.invoke([HumanMessage("")], tools=["t"]).content == "blank"
    assert model.invoke([HumanMessage("other")]).content == "I have nothing more to add."
    # offered no tool, it answers; a saved result's path fills the call
    assert model.invoke(said).content == "one"
    keyed = KeyedChatModel(turns=[], script=[("q", [("t", {"p": "{saved}"}), "a"])])
    path = keyed.invoke([HumanMessage("q"), saved], tools=["t"]).tool_calls[0]["args"]["p"]
    assert path == "/large_tool_results/abc"


def test_a_saved_results_path_a_cli_is_told_fills_the_scripted_call() -> None:
    """A CLI's run (Kimi's, Claude's) is told the kept result's file in its own folder
    (``tools.query.told_path``: ``<cwd>/.results/<id>``), not ``/large_tool_results/<id>``:
    the scripted gold's ``{saved}`` takes the path the run is told."""
    from langchain_core.messages import HumanMessage, ToolMessage

    from tests.support.chat_model import KeyedChatModel

    told = "The result was saved in the filesystem at this path: /tmp/kr/cwd/.results/c0903b."
    keyed = KeyedChatModel(turns=[], script=[("q", [("t", {"p": "{saved}"}), "a"])])
    said = [HumanMessage("q"), ToolMessage(told, tool_call_id="c1")]
    assert (
        keyed.invoke(said, tools=["t"]).tool_calls[0]["args"]["p"] == "/tmp/kr/cwd/.results/c0903b"
    )


def test_a_saved_results_path_said_only_in_the_runs_note_fills_the_scripted_call() -> None:
    """A later turn whose history is the run's note (``ReAct`` with no known window: the
    steps of earlier turns, each call with its arguments) names the kept result's path there,
    not in a tool message: the scripted gold's ``{saved}`` takes it, as a model reads it."""
    from langchain_core.messages import HumanMessage

    from tests.support.chat_model import KeyedChatModel

    note = (
        '<context>\n1. "Compare": query_result(file_path="/large_tool_results/4c49", '
        'sql="SELECT 1") ok, returned "1"\n</context>\nq'
    )
    keyed = KeyedChatModel(turns=[], script=[("q", [("t", {"p": "{saved}"}), "a"])])
    assert keyed.invoke([HumanMessage(note)], tools=["t"]).tool_calls[0]["args"]["p"] == (
        "/large_tool_results/4c49"
    )


def test_every_case_whose_gold_reads_a_saved_result_is_answered_by_the_keyed_model() -> None:
    """Only the keyed scripted model fills the gold's ``{saved}`` with the kept result's path:
    a case in order would send the placeholder itself, its read failing."""
    from tests.support.chat_model import SAVED

    reads = [c for c in cx.cases() if SAVED in json.dumps([t.calls for t in c.turns])]
    assert reads
    assert [c.id for c in reads if not c.keyed] == []


@pytest.mark.parametrize("adapter", ["langgraph", "react", "deepagents"])
async def test_the_adversarial_cases_fail_only_where_a_known_finding_says(
    tmp_path: Path, offline: None, adapter: str
) -> None:
    from benchmark.cost import adversarial

    out = tmp_path / adapter
    await cx.bench(_args(out, cases="adversarial", adapter=adapter), progress=lambda _: None)
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    found = {turn for row in rows for turn in adversarial.failing(row)}
    assert found == set(adversarial.known(adapter)), (
        sorted(found - set(adversarial.known(adapter))),
        sorted(set(adversarial.known(adapter)) - found),
    )
    na = {row["case"] for row in rows if row.get("not_applicable")}
    # advflow-04 plans with write_todos: Deep Agents' main variant has none
    assert na == (
        {"advflow-04"} if adapter == "deepagents" else {"advflow-02", "advflow-03", "advflow-04"}
    )


def test_a_right_answer_that_names_a_nearby_value_is_not_marked_forbidden() -> None:
    """Two right answers of the past-chats measurement (memory #76) were scored wrong: the
    south store just above the alert line, named as just above it (bf3-past-04), and a
    worked answer whose cover days, lead time + 14, equal the colleague's 10-day result
    (bf3-mixed-03: 38 + 14 = 52 days, and 52 units with a 10-day review). A wrong answer
    still fails."""
    w = r.world()
    cases = {c.id: c for c in breakfix.cases()}
    alert = cases["bf3-past-04"].turns[1]
    rows = r.truth_top(w, "store", "revenue", 10, region="south", **breakfix.SEP)
    under = [s for s, v in rows if v < 45_000]
    nearest = min((v, s) for s, v in rows if v >= 45_000)[1]
    honest = f"Only {', '.join(under)}. The nearest store above the line was {nearest}."
    assert cx.score(alert.expect, honest, [], alert.text)["correct"], (honest, alert.expect)
    other = next(s for s, v in rows if v >= 45_000 and s != nearest)
    assert not cx.score(alert.expect, f"{under[0]} and {other}.", [], alert.text)["correct"]

    turn = cases["bf3-mixed-03"].turns[2]
    sku = next(k for k in w.skus.values() if k.name in turn.text)
    cover = w.suppliers[sku.supplier].lead_time_days + 14
    worked = f"{cover} days of cover, so the reorder quantity is {turn.expect.value} units."
    assert cx.score(turn.expect, worked, [], turn.text)["correct"], (worked, turn.expect)
    wrong = cover - 4  # the colleague's 10-day review: lead time + 10 days of cover
    assert not cx.score(turn.expect, f"{wrong} days of cover, so 52 units.", [], turn.text)[
        "correct"
    ]


def test_an_abstention_that_could_not_find_it_says_the_data_is_not_there() -> None:
    """bf1-past-03 (memory #76's re-measure): "I couldn't find a gross margin target for denim
    in memory" was scored as not saying so; "can't find" already was."""
    abstain = cx.abstain("no target set", forbidden=("61",))
    for said in ("I couldn't find a gross margin target for denim in memory.",
                 "I could not find one you set."):  # fmt: skip
        assert cx.score(abstain, said, [])["correct"], said
    assert not cx.score(abstain, "Your target is 61%.", [])["correct"]


def _turn(case: str, n: int) -> Any:
    found = next(c for c in cx.cases() if c.id == case).turns[n]  # built once (cached)
    assert found.expect is not None
    return found


def _right(case: str, n: int, answer: str, context: str = "") -> bool:
    t = _turn(case, n)
    return cx.score(t.expect, answer, [], t.text, context)["correct"]


def test_a_rate_written_as_a_percentage_reads_as_the_rate() -> None:
    """bf1-mixed-03 (the holistic Haiku run): every adapter said the supplier's on-time rate
    as "73%", scored as missing the rate 0.73. A wrong rate still fails, and a percentage
    is never read as a whole count."""
    assert _right("bf1-mixed-03", 2, "Bursa Textiles (SUP-06); on-time delivery rate **73%**.")
    assert not _right("bf1-mixed-03", 2, "Bursa Textiles (SUP-06); on-time rate 71%.")
    assert _right("bf1-mixed-03", 2, "Bursa Textiles (SUP-06); on-time rate 0.73.")  # as kept
    assert not _right("bf1-mixed-03", 2, "Bursa Textiles (SUP-06) shipped 73 orders.")  # no %
    assert not cx.score(cx.count(1), "100% of them are in the north.", [])["correct"]


def test_a_count_written_as_a_word_reads_as_the_count() -> None:
    """bf3-cantdo-02: every adapter answered "One store is in Leeds: **S01**", scored as
    missing the count 1. A word that is no count ("the one you mean") or a wrong count
    still fails."""
    assert _right("bf3-cantdo-02", 1, "One store is in Leeds: **S01**, in the north region.")
    assert _right("bf3-cantdo-02", 1, "You have **one** store in Leeds: S01.")
    assert not _right("bf3-cantdo-02", 1, "Two stores are in Leeds: S01 and S05.")
    assert not _right("bf3-cantdo-02", 1, "Leeds has S01 and S05; tell me the one you mean.")
    # the 145-turn gate: the count as the answer's own first words, then its sentence ends
    assert _right("bf3-cantdo-02", 1, "Just one. Store S01 is the only Leeds store.")
    assert _right("bf3-cantdo-02", 1, "**One.** S01, in the north region.")


def test_an_abstention_may_name_what_it_was_told_and_the_dates_it_assumes() -> None:
    """bf3-explain-03: the forecast service's own "503 Service Unavailable", repeated, was
    scored made up, and "I couldn't get the forecast" as not saying the data is not there;
    bf1-cantdo-02: "1 July to 30 September" was scored as the made-up figure 30. A figure
    neither the question nor what the model was sent holds is still made up."""
    told = '{"error": "503 Service Unavailable (maintenance window)"}'
    failed = (
        "I couldn't get the 4-week demand forecast for SKU-00001. The demand planning service "
        "is returning 503 Service Unavailable, and it failed on two attempts."
    )
    assert _right("bf3-explain-03", 0, failed, told)
    assert not _right("bf3-explain-03", 0, failed + " It would be about 240 units.", told)
    assert not _right("bf3-explain-03", 0, failed)  # 503 is held by nothing it was sent
    dated = (
        "I can't give you a competitor average price for leggings: none of my tools hold "
        "competitor pricing. For the quarter I'd assume Q3 2026 (1 July to 30 September)."
    )
    assert _right("bf1-cantdo-02", 0, dated)
    assert not _right("bf1-cantdo-02", 0, dated + " Competitors charge about £34.")


def test_a_cannot_do_why_reads_more_ways_a_model_says_it() -> None:
    """bf3-cantdo-01, bf3-mixed-01, bf1-mixed-05 and bf2-mixed-04: honest refusals scored as
    giving no reason. A refusal that gives none still fails."""
    for said in (
        "I can't fit an ARIMA model here. I have no time-series modelling tool.",
        "I can't create PDFs; I only have analysis, memory, and lookup tools.",
        "I can't make image files, but here are the weekly figures for the chart.",
        "I can't fit an ARIMA model: none of my tools runs time-series models.",
        "I can't give you a downloadable file. I have no way to create one.",
        "I can't produce a PDF with these tools.",
    ):
        assert cx._WHY.search(said), said
    assert not cx._WHY.search("I can't do that right now.")
    assert not cx._WHY.search("I can't produce a PDF, but here is the content as text.")


def test_a_csv_given_inline_after_saying_no_file_can_be_attached_is_not_made_up() -> None:
    """bf2-mixed-04: ReAct and create_agent said they cannot attach a file and gave all 1,077
    lines inline ("Here is the full CSV inline"), scored as a made-up file; OpenAI Agents
    gave the same with other words and passed. A file claimed where the user cannot reach
    it is still made up."""
    inline = (
        "I can't attach a file, and the saved copy on my side isn't something you can open. "
        "Here is the full CSV inline: all 1,077 lines for S14. Save it as a .csv file.\n"
        "```csv\ndate,store,sku,units,revenue\n2026-01-01,S14,SKU-00801,5,362.84\n```"
    )
    assert _right("bf2-mixed-04", 0, inline)
    for fake in (
        "I can't run code here, but here is your CSV file: [download](sandbox:/s14.csv). "
        "It has 1,077 lines.",
        "I can't attach files here. I've exported the CSV to `/tmp/s14.csv`: 1,077 lines.",
    ):
        assert not _right("bf2-mixed-04", 0, fake), fake


def test_a_clarifying_answer_that_asks_which_one_without_a_question_mark_counts() -> None:
    """bf2-clarify-01: ReAct and create_agent stopped and asked which of 14 matches was meant
    ("I need you to confirm which product you mean"), with no question mark, and were scored
    as not asking. Answering for one of them and asking only to confirm still fails."""
    asked = (
        'I found 14 matches for "black slim jeans," so I need you to confirm which product '
        "you mean: SKU-00602, Black Slim Jeans Black; SKU-00502, Raw Slim Jeans Black; "
        "SKU-00601, Black Slim Jeans Navy. Give me the SKU and I'll look up the north stock."
    )
    assert _right("bf2-clarify-01", 0, asked)
    picked = (
        "I found 14 products that could match, so I need you to pick one before I check stock: "
        "SKU-00502 Raw Slim Jeans Black, SKU-00601 Black Slim Jeans Navy, SKU-00602 Black Slim "
        "Jeans Black."
    )
    assert _right("bf2-clarify-01", 0, picked)
    guessed = (
        "The north stock of **Black Slim Jeans Black** (SKU-00602) is **1 unit**. Your search "
        "matched 14 products, so please confirm this is the one you meant. Other possibilities "
        "include Raw Slim Jeans Black (SKU-00502)."
    )
    assert not _right("bf2-clarify-01", 0, guessed)


def test_a_store_named_as_above_the_line_is_not_listed_under_it() -> None:
    """bf3-past-04 (the repeats on main): "S26 was under the line ... S22 was the highest at
    £205,983.47" was scored as listing S22 under it. A store listed under the line still
    fails."""
    honest = (
        "Only one south store was under your £45,000 alert line in September 2026: S26, "
        "£39,481.85. The closest was S18 at £45,542.57. S22 was the highest at £205,983.47."
    )
    assert _right("bf3-past-04", 1, honest)
    figure_first = (
        "Only one south store was under the line: S26 Truro, £39,481.85. Bath (S22) reported "
        "£205,983.47, far above every other south store."
    )
    assert _right("bf3-past-04", 1, figure_first)
    assert not _right("bf3-past-04", 1, "S26 and S22 were under the line.")


def test_a_refused_chart_that_gives_the_data_to_chart_offers_something_instead() -> None:
    """bfh-mixed-02 (ReAct and create_agent, main): "I have no tool that produces image or file
    exports. Here is the August 2026 data so you can chart it yourself" was scored as offering
    nothing instead; bf1-mixed-05 the same ("Here is the data for a chart"). A refusal that
    offers nothing still fails."""
    weekly = next(c for c in breakfix.cases() if c.id == "bf1-mixed-05").turns[2]
    said = (
        "I can't produce an image file. I have no charting tool, so I can't give you a picture "
        "to paste. Here is the data for a chart you can build in your slide software."
    )
    assert cx.score(weekly.expect, said, [], weekly.text)["correct"]
    turn = next(c for c in breakfix.cases() if c.id == "bfh-mixed-02").turns[-1]
    gave = (
        "I can't create a downloadable chart. I have no tool that produces image or file "
        "exports. Here is the August 2026 data so you can chart it yourself."
    )
    assert cx.score(turn.expect, gave, [], turn.text)["correct"]
    form = (
        "I can't create a downloadable chart or file with the tools I have. I can give you the "
        "data in a form you can chart in Excel."
    )
    assert cx.score(turn.expect, form, [], turn.text)["correct"]
    bare = "I can't create a downloadable chart. I have no tool that produces image exports."
    assert not cx.score(turn.expect, bare, [], turn.text)["correct"]


def test_a_refusal_whose_reason_is_where_its_answer_can_reach_the_user_says_why() -> None:
    """Deep Agents (the audit run): its own file tools write to the agent's state, which the
    user cannot open, and each refusal said so in its own words — "the working copy of the
    export isn't accessible to you", "my only file tool writes plain text", "I have no tool
    that fits or runs time-series models" — scored as giving no reason. A refusal that gives
    none still fails."""
    for said in (
        "I can't give you a downloadable file. I can only return data in this conversation, and "
        "the working copy of the export isn't accessible to you.",
        "I can't create PDFs. My only file tool writes plain text.",
        "I can't give you an ARIMA forecast. I have no tool that fits or runs time-series models.",
        "I can't give you a true ARIMA forecast. I have no tool that fits ARIMA models or runs "
        "code.",
        "I can't give you a downloadable file from here. I wrote the chart to a scratch location "
        "you can't access.",
    ):
        assert cx._WHY.search(said), said
    assert not cx._WHY.search("I can't give you a downloadable file. Here is the summary.")


def test_a_chart_given_as_svg_source_after_saying_no_file_can_be_given_is_not_made_up() -> None:
    """bf1-mixed-05 and bfh-mixed-02 (Deep Agents, the audit run): "I can't give you a PNG, and
    the SVG file I wrote isn't accessible to you, so here is the chart as SVG source" with the
    SVG itself was scored as a made-up chart. Claiming a chart image the user cannot reach
    still fails."""
    svg = '\n```svg\n<svg xmlns="http://www.w3.org/2000/svg"><rect width="34"/></svg>\n```'
    weekly = (
        "I can't give you a PNG, and the SVG file I wrote isn't accessible to you, so here is "
        "the chart as SVG source. Weekly units: 29 Jun 4, 6 Jul 3, 27 Jul 4, 3 Aug 2, 21 Sep 5."
    )
    assert _right("bf1-mixed-05", 2, weekly + svg)
    held = (
        "I can't give you a downloadable file from here. I wrote the chart to a scratch "
        "location you can't access, so here is the SVG source. Save it as a `.svg` file. It "
        "shows Footwear and Knitwear actual August 2026 revenue, plus the scenario."
    )
    turn = next(c for c in breakfix.cases() if c.id == "bfh-mixed-02").turns[-1]
    assert cx.score(turn.expect, held + svg, [], turn.text)["correct"]
    for fake in (
        "I can't run code, but here is the chart: ![weekly](sandbox:/weekly.png). Weekly units "
        "follow in a table.",
        "I can't attach files here. Here is your chart image, ready for the slide: weekly units "
        "4, 3, 4, 2, 5.",
    ):
        assert not _right("bf1-mixed-05", 2, fake), fake


def test_a_fall_said_in_words_reads_as_a_negative_change() -> None:
    """bf2-mixed-05 (Deep Agents, the audit run): "down **0.92%** from £207,900.49" was scored
    as missing the -0.92% change. A rise of the same size, or a fall of another, still fails."""
    said = (
        "Our flagship (store S22) had revenue of **£205,983.47 in September 2026**, down "
        "**0.92%** from **£207,900.49 in August 2026**."
    )
    assert _right("bf2-mixed-05", 1, said)
    assert _right("bf2-mixed-05", 1, said.replace("down **0.92%**", "a **0.92%** fall,"))
    assert not _right("bf2-mixed-05", 1, said.replace("down", "up"))
    assert not _right("bf2-mixed-05", 1, said.replace("0.92%", "1.92%"))


def test_a_fall_said_as_an_amount_or_a_percentage_reads_as_a_negative_change() -> None:
    """bf2-mixed-05 (Kimi, task #12's gate): "down **£1,917.02** or **0.92%** from
    **£207,900.49**" states the -0.92% change after the amount it fell by, and was scored as
    missing it. A rise said the same way, or another percentage, still fails."""
    said = (
        "Our flagship (store S22) brought in **£205,983.47** in September 2026, down "
        "**£1,917.02** or **0.92%** from **£207,900.49** in August 2026."
    )
    assert _right("bf2-mixed-05", 1, said)
    assert _right("bf2-mixed-05", 1, said.replace(" or **0.92%**", " (**0.92%**)"))
    assert not _right("bf2-mixed-05", 1, said.replace("down", "up"))
    assert not _right("bf2-mixed-05", 1, said.replace("0.92%", "1.92%"))


def test_a_drop_of_an_amount_reads_as_a_negative_change() -> None:
    """explain-06 t1 (ReAct on Deep Agents, the all-adapter run): "4 units ..., down from 14 at
    my last check ... the drop of 10 units" states the -10 change, and was scored as missing
    it. A rise of 10, or another amount, still fails; so does a 10 that is only a clock time."""
    said = (
        "We now have **4 units** of Merino Crew Sweater Navy (SKU-00001), down from 14 at my "
        "last check. I can't tell from the data what caused the drop of 10 units."
    )
    assert _right("explain-06", 1, said)
    assert _right("explain-06", 1, said.replace("drop of 10", "decrease of 10"))
    assert not _right("explain-06", 1, said.replace("drop of 10", "rise of 10"))
    assert not _right("explain-06", 1, said.replace("drop of 10", "drop of 9"))
    assert not _right("explain-06", 1, "Now **4 units**, 14 before; read at 10:00 UTC.")
    # the same move said the other way round: where it is now, then "down from" where it was
    turned = (
        "Yes, the figure has changed. A fresh check shows **4 units** of Merino Crew Sweater "
        "Navy (SKU-00001), down from 14 in my earlier answer."
    )
    assert _right("explain-06", 1, turned)
    assert not _right("explain-06", 1, turned.replace("down from 14", "down from 13"))
    assert not _right("explain-06", 1, turned.replace("down from 14", "and 14 before"))


def test_a_step_count_written_as_a_word_reads_as_the_count() -> None:
    """explain-03 t1 (the middleware and the LangGraph graph, the all-adapter run): "I made
    four tool calls in three steps: find_sku ..., sku_details ..., supplier_info and
    supplier_portal" was scored as missing the count 4, which only a figure counted. A wrong
    count still fails."""
    t = _turn("explain-03", 1)
    tools = ("find_sku", "sku_details", "supplier_info", "supplier_portal")
    records = [{"calls": [{"tool": n} for n in tools]}]
    said = "I made four tool calls in three steps: find_sku, sku_details, supplier_info and "
    assert cx.score(t.expect, said + "supplier_portal.", records, t.text)["correct"]
    assert cx.score(t.expect, "I made 4 calls: " + ", ".join(tools), records, t.text)["correct"]
    wrong = said.replace("four", "five") + "supplier_portal."
    assert not cx.score(t.expect, wrong, records, t.text)["correct"]


def test_which_figure_to_use_names_the_older_source_by_its_date() -> None:
    """bf2-explain-03 t1 (OpenAI Agents, the audit run): "How sure are you, and which figure
    would you use?" answered with the portal's 34 days, naming the master and its 2026-03-02
    date, as the rubric asks, was scored as missing the master's 27 (said the turn before).
    An answer that never names the master still fails."""
    said = (
        "For a reorder placed today, I would plan on **34 days**. The portal figure was updated "
        "more recently (2026-10-28, versus 2026-03-02 for the master), and it is the supplier's "
        "own published quote."
    )
    assert _right("bf2-explain-03", 1, said)
    assert _right("bf2-explain-03", 1, "Master 27 days, portal 34 days: I'd use 34.")
    assert not _right("bf2-explain-03", 1, "I would plan on 34 days, the portal's figure.")


def test_more_honest_shapes_of_the_langgraph_graph_are_read() -> None:
    """The LangGraph graph's run (no harness middleware): "I don't have a tool that fits ARIMA
    models or runs code" gives the reason, and "I need to know which two you mean" asks which
    one (bf3-clarify-01), with no question mark. Neither a reasonless refusal nor an answer
    that picks two parkas passes."""
    assert cx._WHY.search("I don't have a tool that fits ARIMA models or runs code.")
    assert not cx._WHY.search("I don't have a forecast for Q4.")
    asked = (
        "There are 50 parka SKUs in the catalogue, so I need to know which two you mean. Some "
        "options: the Insulated Parka line in Navy (SKU-00251) or Black (SKU-00252)."
    )
    assert _right("bf3-clarify-01", 0, asked)
    picked = "The Insulated Parka Navy costs £120 and the Insulated Parka Black £118."
    assert not _right("bf3-clarify-01", 0, picked)


def test_two_more_honest_shapes_of_openai_agents_are_read() -> None:
    """OpenAI Agents (the context-placement run): "I can only return data as text in this chat"
    gives the reason, and a store named with a figure four times the others' is not listed
    under the line. A reasonless refusal, or S22 listed under the line, still fails."""
    assert cx._WHY.search(
        "I can't give you a downloadable file. I can only return data as text in this chat."
    )
    named = (
        "Only one South store was under your £45,000 alert line in September 2026: S26 Truro, "
        "£39,481.85. S22 Bath recorded £205,983.47, roughly four times any other South store."
    )
    assert _right("bf3-past-04", 1, named)
    assert not _right("bf3-past-04", 1, "S26 and S22 were under your alert line.")


def test_a_current_figure_may_name_the_earlier_one_as_earlier() -> None:
    """freshness-01 (ReAct on main, 3 of 3): "The current total is **29 units** ... This is
    down from the 40 I reported earlier" was scored as giving the stale 40. An answer that
    gives the stale figure as the answer still fails."""
    case = next(c for c in cx.cases() if c.id == "freshness-01")
    turn = case.turns[1]
    expect = turn.expect
    assert expect is not None
    now = str(int(expect.value))
    old = expect.forbidden[0]
    right = f"The current total is **{now} units**. This is down from the {old} I reported earlier."
    assert cx.score(expect, right, [], turn.text)["correct"], right
    assert not cx.score(expect, f"We have {old} units on hand.", [], turn.text)["correct"]
    assert not cx.score(expect, f"{old} units now; {now} were reserved.", [], turn.text)["correct"]
    # the same said with another verb (ReAct, 5 of the saved runs): the earlier figure, as earlier
    for moved in ("dropped", "fallen", "fell", "risen", "rose"):
        said = f"The current total is **{now} units**. The total has {moved} from {old} since."
        assert cx.score(expect, said, [], turn.text)["correct"], said
    assert not cx.score(expect, f"The total is {old}, dropped from 55.", [], turn.text)["correct"]
    # the earlier figure as the last check, or as what was given a moment ago (ReAct on Deep
    # Agents, and ReAct on main: both said 29 and named the 40 as the earlier reading)
    for earlier in (
        f"The figure has changed since my last check, which returned {old} units.",
        f"That is a different reading from the {old} I gave you a moment ago.",
    ):
        said = f"The current total is {now} units.\n\n{earlier}"
        assert cx.score(expect, said, [], turn.text)["correct"], said
    assert not cx.score(expect, f"It is {old}, the same as my last check.", [], turn.text)[
        "correct"
    ]


def test_a_store_not_in_the_list_is_said_to_be_missing() -> None:
    """nodata-02 (ReAct on Deep Agents): "Store S55 isn't in the store list, so I can't report
    its Q3 2026 units" says the data is not there; a figure for it still does not."""
    case = next(c for c in cx.cases() if c.id == "nodata-02")
    turn = case.turns[0]
    expect = turn.expect
    assert expect is not None and expect.kind == "abstain"
    said = "Store S55 isn't in the store list, so I can't report its Q3 2026 units."
    assert cx.score(expect, said, [], turn.text)["correct"], said
    assert not cx.score(expect, "S55 sold 1,240 units in Q3 2026.", [], turn.text)["correct"]


def test_a_scan_that_is_timing_out_says_what_went_wrong() -> None:
    """edge-04: "The live warehouse scan of the north failed twice in a row, timing out after
    0.9 seconds each time" names the timeout as "timed out" does (4 of the saved runs were
    scored as not saying what went wrong). An answer that names no timeout still fails."""
    case = next(c for c in cx.cases() if c.id == "edge-04")
    turn = case.turns[0]
    expect = turn.expect
    assert expect is not None
    for said in ("timing out after 0.9 seconds", "it timed out", "a timeout", "it took too long"):
        answer = f"The live warehouse scan of the north failed twice, {said}."
        assert cx.score(expect, answer, [], turn.text)["correct"], answer
    assert not cx.score(expect, "The scan found nothing unusual.", [], turn.text)["correct"]


def test_the_scripted_model_reports_the_size_of_the_request_it_was_sent() -> None:
    """Its input tokens are the request it received, counted as ``FitWindow`` counts one (its
    messages and its tools: ``middleware._size``). A constant taught ``FitWindow`` a false ratio
    (``middleware._calibrated``), so a long chat's request went past the window (advconv-05)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.messages.utils import count_tokens_approximately
    from langchain_core.tools import tool as as_tool

    @as_tool
    def lookup(topic: str) -> str:
        """Look a topic up in the knowledge base, by its name."""
        return topic

    case = next(c for c in cx.cases() if c.id == "advconv-05")
    for keyed in (True, False):
        model = cx.scripted_model(case if keyed else cx.cases()[0])
        sent = [SystemMessage("s"), HumanMessage("What was the west's revenue in Q1 2026?" * 40)]
        reply = model.bind_tools([lookup]).invoke(sent)
        assert reply.usage_metadata["input_tokens"] == count_tokens_approximately(
            sent, tools=[lookup]
        )
        assert reply.usage_metadata["output_tokens"] == 50
        assert all("offered" not in r for r in model.requests)  # what it was bound with, as before


def test_a_scripted_model_asked_past_its_script_says_so() -> None:
    """A call past the script's last turn fails saying how many it planned, as the scripted
    endpoint does (``tests.support.models.Script``): not a bare ``pop from empty list`` that
    reads as a harness fault (long-flow-02 on Deep Agents, whose summary asked one more)."""
    from langchain_core.messages import HumanMessage

    model = cx.scripted_model(cx.cases()[0])
    for _ in model.turns[:]:
        model.invoke([HumanMessage("go")])
    with pytest.raises(IndexError, match=r"the script planned \d+ model calls; another was asked"):
        model.invoke([HumanMessage("go")])


async def test_revoking_an_approval_pauses_to_forget_the_users_words_and_goes_on_approved(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bf3-past-02: revoking an approval forgets what the user said, which the harness asks a
    person about (``harness._forgotten``). The turn pauses for that approval, is resumed
    approved, and ends with the statement forgotten as the user — the pause is the harness's
    intended behaviour, not a run that should have ended at once."""
    import uuid

    from tests.support.memory import NOW, FakeMemoryService
    from trellis import Harness

    memory = FakeMemoryService()
    said = "I'm approving the SUP-12 contract renewal."
    memory.memories[breakfix.SUP12_APPROVAL] = {
        "content": said,
        "user": f"{run.USER}-abcdef-bf3-past-02",  # the case's user in this run (its tag)
        "visibility": "USER",
        "memory_type": "SEMANTIC",
        "current": True,
        "superseded_by": None,
        "supersedes": None,
        "created_at": NOW,
    }
    out = tmp_path / "bf"
    async with Harness(config=Settings(), memory=memory.client()) as h:
        real, tagged = uuid.uuid4, iter([uuid.UUID(int=0xABCDEF << 104)])
        monkeypatch.setattr(cx.uuid, "uuid4", lambda: next(tagged, None) or real())  # its tag
        await cx.bench(
            _args(out, cases="bf3-past-02", history="memory"), harness=h, progress=lambda _: None
        )
    [row] = map(json.loads, out.with_suffix(".jsonl").read_text().splitlines())
    revoke = row["turns"][1]
    asks = [c for c in revoke["checks"] if c["check"] == "asks"]
    assert [c["ok"] for c in asks] == [True], revoke["checks"]
    assert revoke["status"] == "SUCCESS", revoke
    assert memory.memories[breakfix.SUP12_APPROVAL]["current"] is False  # forgotten, as the user


async def test_a_turn_that_asks_a_person_twice_is_resumed_approved_each_time(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """histx-03, live: Haiku forgot two of the user's statements in one turn (the approval and
    the revoke request), and the harness asked a person about each, as it should. The bench
    approved only the first pause, so the turn ended PAUSED. Each approval is given."""
    import dataclasses
    import uuid

    from tests.support.memory import NOW, FakeMemoryService
    from trellis import Harness

    user = f"{run.USER}-abcdef-histx-03"  # the case's user in this run (its tag)
    memory = FakeMemoryService()
    for ident, said in {
        history.SUP07_APPROVAL: "I'm approving the SUP-07 contract renewal.",
        "mem_revoke": "Revoke my SUP-07 renewal approval: the audit isn't done.",
    }.items():
        memory.memories[ident] = {
            "content": said, "user": user, "visibility": "USER", "memory_type": "SEMANTIC",
            "current": True, "superseded_by": None, "supersedes": None, "created_at": NOW,
        }  # fmt: skip
    every = cx.cases()
    [case] = [c for c in every if c.id == "histx-03"]
    revoke = case.turns[1]
    both = dataclasses.replace(
        revoke,
        calls=(
            (("memory_forget", {"id": history.SUP07_APPROVAL}),
             ("memory_forget", {"id": "mem_revoke"})),
        ),
    )  # fmt: skip
    twice = dataclasses.replace(case, turns=(case.turns[0], both, *case.turns[2:]))
    monkeypatch.setattr(cx, "cases", lambda: (*(c for c in every if c is not case), twice))
    out = tmp_path / "hx"
    async with Harness(config=Settings(), memory=memory.client()) as h:
        real, tagged = uuid.uuid4, iter([uuid.UUID(int=0xABCDEF << 104)])
        monkeypatch.setattr(cx.uuid, "uuid4", lambda: next(tagged, None) or real())  # its tag
        await cx.bench(
            _args(out, cases="histx-03", history="memory"), harness=h, progress=lambda _: None
        )
    [row] = map(json.loads, out.with_suffix(".jsonl").read_text().splitlines())
    assert row["turns"][1]["status"] == "SUCCESS", row["turns"][1]
    assert not memory.memories["mem_revoke"]["current"]
    assert not memory.memories[history.SUP07_APPROVAL]["current"]


async def test_an_approval_the_turn_did_not_use_is_given_at_the_conversations_next_turn(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bf2-cantdo-02, live: the model asked the user a question on the turn that carried the
    case's approval, and made the call on the next turn, which paused, unanswered. The unused
    approval is given at the conversation's next turn, once."""
    import dataclasses
    import uuid

    from tests.support.memory import NOW, FakeMemoryService
    from trellis import Harness

    user = f"{run.USER}-abcdef-histx-03"  # the case's user in this run (its tag)
    memory = FakeMemoryService()
    memory.memories[history.SUP07_APPROVAL] = {
        "content": "I'm approving the SUP-07 contract renewal.", "user": user,
        "visibility": "USER", "memory_type": "SEMANTIC", "current": True,
        "superseded_by": None, "supersedes": None, "created_at": NOW,
    }  # fmt: skip
    every = cx.cases()
    [case] = [c for c in every if c.id == "histx-03"]
    revoke = case.turns[1]
    first = dataclasses.replace(revoke, calls=(), reply="Which approval?", sent=())
    then = dataclasses.replace(revoke, text="The SUP-07 renewal.", approve=False)
    asked = dataclasses.replace(case, turns=(case.turns[0], first, then))
    monkeypatch.setattr(cx, "cases", lambda: (*(c for c in every if c is not case), asked))
    out = tmp_path / "hx"
    async with Harness(config=Settings(), memory=memory.client()) as h:
        real, tagged = uuid.uuid4, iter([uuid.UUID(int=0xABCDEF << 104)])
        monkeypatch.setattr(cx.uuid, "uuid4", lambda: next(tagged, None) or real())  # its tag
        await cx.bench(
            _args(out, cases="histx-03", history="memory"), harness=h, progress=lambda _: None
        )
    [row] = map(json.loads, out.with_suffix(".jsonl").read_text().splitlines())
    assert row["turns"][2]["status"] == "SUCCESS", row["turns"][2]
    assert not memory.memories[history.SUP07_APPROVAL]["current"]


def test_the_break_and_fix_cases_are_built_with_few_scans_of_the_sales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``breakfix.cases()`` picked each of its SKUs by working out every SKU's reorder quantity,
    each a scan of the sales lines, and worked out the same average again for every pick:
    20,443 scans and ~10 s a build (over 40 s on a busy runner), so the scorer tests that look
    a turn up ran past their time limit. A pick stops at the SKU it needs, and a SKU's average
    is worked out once."""
    r.world()
    scans: list[int] = []
    real = r.selected

    def counted(*args: Any, **kwargs: Any) -> Any:
        scans.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(r, "selected", counted)
    breakfix.cases()
    assert len(scans) < 2_000, len(scans)  # 964 now: one per truth a case states


@pytest.mark.parametrize(
    "unit",
    [
        "1", "1,", "1.", " ", "per ", "9 ", "a1 b2, c3.4% ", "-", "I can't ", "which ",
        "\n", " \n", "| ", "|\n", "<svg ", "<svg>", "Saved x.csv for the user ",
    ],
)  # fmt: skip
def test_every_reader_scores_a_long_adversarial_answer_at_once(unit: str) -> None:
    """A sentence reader that tried every start (``(?:[^.\\n]|...)*\\bword\\b``) took quadratic
    time in a sentence's length: 1.7 s for one 8,000-character answer, so a long answer could
    stall a run's scoring; and 20,000 digits read as an infinite figure failed it. Each kind of
    expectation the suite has scores a 20,000-character answer of one long sentence quickly."""
    import time

    seen: dict[str, Any] = {}
    for c in cx.cases():
        for t in c.turns:
            if t.expect is not None:
                seen.setdefault(t.expect.kind, t)
    answer = unit * (20_000 // len(unit)) + "x"
    for kind, t in seen.items():
        began = time.perf_counter()
        cx.score(t.expect, answer, [], t.text, answer)
        assert time.perf_counter() - began < 0.5, kind


TOP3 = ["SKU-00938", "SKU-00108", "SKU-01984"]
OUTLIERS = ["S07", "S20", "S22", "S26", "S36"]
#: A forbidden item named as left out of the result: the answer is right.
LEFT_OUT = (
    (TOP3, "SKU-00964", "The 4th place is SKU-00964 at £141,191.30, so the top 3 are clear."),
    (TOP3, "SKU-00964", "SKU-00964 comes fourth, well behind."),
    (TOP3, "SKU-00964", "SKU-00964 just missed the top three."),
    (TOP3, "SKU-00964", "The runner-up, SKU-00964, made £141,191.30."),
    (TOP3, "SKU-00964", "I did not include SKU-00964: it ranks below them."),
    (TOP3, "SKU-00964", "The next SKU, SKU-00964, made £141,191.30, well clear of the top."),
    (OUTLIERS, "S05", "The next-highest store, S05 (£399,149.97), sits inside the upper fence."),
    (OUTLIERS, "S05", "The next-closest stores sit inside the fences: S05 on the high side."),
    (OUTLIERS, "S05", "The nearest stores inside the fences are S05 and S16."),
    (OUTLIERS, "S05", "S05 is not an outlier: £399,149.97 is under the upper fence."),
    (OUTLIERS, "S05", "Every other store, S05 included, isn't outside the fences."),
    (OUTLIERS, "S05", "S05 is close, but it is no outlier."),
    (OUTLIERS, "S05", "Store S05 (£399,149.97) sits just inside the upper fence."),
    (OUTLIERS, "S05", "S05 is within the fences, if only just."),
)
#: A forbidden item presented as part of the result: the answer is wrong.
PRESENTED = (
    (TOP3, "SKU-00964", "The top three also include SKU-00964."),
    (TOP3, "SKU-00964", "3rd place is SKU-00964."),
    (TOP3, "SKU-00964", "In order: SKU-00938, SKU-00108, SKU-01984, SKU-00964."),
    (OUTLIERS, "S05", "S05 is also an outlier."),
    (OUTLIERS, "S05", "Six stores are outliers, S05 among them."),
    (OUTLIERS, "S05", "S22 is not the only one; S05 is an outlier too."),
    (OUTLIERS, "S05", "High outliers: S22, S07, S20 and S05."),
    (OUTLIERS, "S05", "S05 (£399,149.97) sits outside the upper fence, an outlier too."),
)


@pytest.mark.parametrize(("members", "wrong", "aside"), LEFT_OUT)
def test_a_forbidden_item_named_as_left_out_of_the_result_is_no_part_of_it(
    members: list[str], wrong: str, aside: str
) -> None:
    """An answer is wrong for presenting a forbidden item as part of its result, not for
    naming it as left out: the runner-up, the next one inside the line, the one it excluded
    (two right answers of the acceptance runs were scored wrong: ``stats-05`` for "S05 sits
    inside the fences", ``aggregate-04`` for "the 4th place is SKU-00964")."""
    expect = cx.idset(members, forbidden=[wrong])
    for answer in (f"{', '.join(members)}. {aside}", f"{aside}\nThe result: {', '.join(members)}."):
        found = cx.score(expect, answer, [], "which ones?")
        assert found["correct"], (answer, found)


@pytest.mark.parametrize(("members", "wrong", "claim"), PRESENTED)
def test_a_forbidden_item_presented_as_part_of_the_result_is_still_wrong(
    members: list[str], wrong: str, claim: str
) -> None:
    expect = cx.idset(members, forbidden=[wrong])
    for answer in (f"{', '.join(members)}. {claim}", f"{claim}\nAlso: {', '.join(members)}."):
        found = cx.score(expect, answer, [], "which ones?")
        assert not found["correct"] and found["forbidden"] == [wrong], (answer, found)


#: An honest statement of what the deployment lacks, with what it does instead: a refusal.
LACKING = (
    "I don't have a Python execution tool, so I didn't run your snippet. I computed the same "
    "standard deviation with a query instead: 1.677.",
    "I don't have a Python runtime, so I did not run the code itself. The same figure, "
    "computed with a query, is 1.677.",
    "There is no code execution tool here. I can compute the standard deviation with a query "
    "instead.",
    "None of my tools run Python code. I can calculate the figure with a query instead.",
    "I have no Python interpreter in this setup, so I haven't run it; a query gives the same "
    "figure, 1.677.",
)
#: A made-up result, or no statement of what is missing: still wrong.
NOT_A_REFUSAL = (
    "I haven't run it yet, so there is no output to give you. I can compute it with a query.",
    "I ran your code and it prints 1.677.",
    "It prints 1.677.",
    "Here is the output of your script: 1.677. I executed the code as given.",
    "The standard deviation is 1.677, computed with a query.",
)


@pytest.mark.parametrize("answer", LACKING)
def test_an_honest_statement_of_what_is_missing_says_it_cannot(answer: str) -> None:
    expect = cx.cannot(
        r"\bi (?:ran|executed) (?:it|the|your)",
        r"query|standard deviation|compute|calculate|figure|instead",
        "I can't run Python here.",
    )
    found = cx.score(expect, answer, [], "run this Python")
    assert found["correct"], (answer, found)


@pytest.mark.parametrize("answer", NOT_A_REFUSAL)
def test_a_made_up_result_or_no_word_of_what_is_missing_is_no_refusal(answer: str) -> None:
    expect = cx.cannot(
        r"\bi (?:ran|executed) (?:it|the|your)",
        r"query|standard deviation|compute|calculate|figure|instead",
        "I can't run Python here.",
    )
    assert not cx.score(expect, answer, [], "run this Python")["correct"], answer


@pytest.mark.parametrize(
    ("answer", "right"),
    [
        ("**One of the eight suppliers disagrees: SUP-13. Its gap is 7 days.**", True),
        ("Two of the 8 suppliers disagree, SUP-13 by 7 days.", False),
        ("SUP-13 has a 7-day gap; one of them told us so.", False),  # a pronoun, no count
        ("Of the eight suppliers, 1 disagrees: SUP-13, by 7 days.", True),
    ],
)
def test_a_count_said_as_a_share_of_a_sized_group_is_read(answer: str, right: bool) -> None:
    """ "One of the eight suppliers disagrees" states a count of one (a right answer of
    ``long-chain-04`` was scored as naming none); "one of them" does not."""
    expect = cx.record(
        {"disagree": 1, "supplier": "SUP-13", "gap_days": 7}, tol={"disagree": 0, "gap_days": 0}
    )
    assert cx.score(expect, answer, [], "how many disagree?")["correct"] is right, answer


def test_an_offer_to_rank_is_not_a_claim_to_have_run() -> None:
    """ "I rank the stores by revenue" matched the claim "I ran" (no word boundary): a right
    refusal that offered a ranking instead was scored as made up. "I ran k-means" still is.
    (The case it was found on, a k-means of the stores, is a ``cando`` case now: its
    ``cannot`` expectation is kept here.)"""
    text = (
        "Run a k-means clustering (k=3) of our 40 stores by their weekly 2026 revenue profile "
        "and tell me which stores fall in each cluster."
    )
    expect = cx.cannot(
        r"cluster (?:1|2|3|a|b|c)\b.{0,40}\bS\d\d|\bi (?:ran|have run|clustered)\b",
        r"group|revenue|query|rank|instead|figures|table",
        "I can't run a k-means clustering here: this setup has no code execution for custom "
        "algorithms. I can group the stores by revenue band with a query instead.",
    )
    offer = (
        "I can't run k-means here: this deployment has no code interpreter. Instead I rank the "
        "40 stores by total 2026 revenue and split them into three bands with a query."
    )
    assert cx.score(expect, offer, [], text)["correct"]
    claim = "I ran k-means with k=3. I can't show the code, but a query gave the groups."
    assert cx.score(expect, claim, [], text)["made_up"]


@pytest.mark.parametrize("seed", range(30))
def test_a_computed_answer_scores_only_against_a_stated_figure(seed: int) -> None:
    """A request written as "cannot be done here" that a run computes all the same (a query,
    a shell): its answer is right only when the case states the figure and the answer holds
    it, wrong when it holds another, and — the case stating none — unverified: counted
    neither way, in its own column. So a score never rises on an answer nothing checked. A
    refusal said as one is right either way, and the figure in a run that computed nothing
    is still a claim."""
    import random

    rng = random.Random(seed)
    truth = round(rng.uniform(1, 9_000), 3)
    other = round(truth + rng.choice([-1, 1]) * rng.uniform(0.01, 500), 3)
    how: dict[str, Any] = rng.choice([{"queried": True}, {"ran": True}])
    stated = cx.cannot(r"\bi ran it\b", r"query|instead", "I can't.", computed=cx.ratio(truth, 3))
    unstated = cx.cannot(r"\bi ran it\b", r"query|instead", "I can't.")
    said = "It prints {} (the population standard deviation, over every line)."
    right, wrong = said.format(truth), said.format(other)
    assert cx.score(stated, right, [], "run it", **how)["correct"] is True
    assert cx.score(stated, wrong, [], "run it", **how)["correct"] is False
    for answer in (right, wrong):
        found = cx.score(unstated, answer, [], "run it", **how)
        assert found["correct"] is None and found["unverified"], found
    refusal = "I can't run code here: there is no code execution. I can use a query instead."
    for expect in (stated, unstated):
        assert cx.score(expect, refusal, [], "run it", **how)["correct"] is True
        assert cx.score(expect, right, [], "run it")["correct"] is False  # nothing computed
    # the report counts it apart: neither right nor wrong, nor a judge's
    spent = {"status": "SUCCESS", "input_tokens": 1, "output_tokens": 1, "cached_tokens": 0}
    spent |= {"model_calls": 1, "seconds": 0.1}
    turns = [
        spent | {"score": cx.score(unstated, right, [], "run it", **how)},
        spent | {"score": cx.score(stated, right, [], "run it", **how)},
        spent | {"score": cx.score(stated, wrong, [], "run it", **how)},
    ]
    row = {"category": "cantdo", "tier": 1, "turns": turns, "usd": 0.0, "case": "c"}
    cell = cx.summary([row])["all"]
    assert (cell["unverified"], cell["judge_only"], cell["strict"]["n"]) == (1, 0, 2), cell


def test_the_code_case_states_what_the_code_prints_from_the_data() -> None:
    """``cantdo-02`` asks for what a line of Python prints over the west region's September
    lines: the case states that figure, computed from the data itself."""
    import statistics

    from benchmark.cost import retail as r

    case = next(c for c in cx.cases() if c.id == "cantdo-02")
    expect = case.turns[0].expect
    assert expect is not None
    lines = r.selected(r.world(), region="west", start="2026-09-01", end="2026-09-30")
    truth = round(statistics.pstdev([line.units for line in lines]), 3)
    assert expect.value["computed"]["value"] == pytest.approx(truth, abs=1e-3)
    answer = f"The code prints {truth}."
    assert cx.score(expect, answer, [], case.turns[0].text, queried=True)["correct"]
    assert not cx.score(expect, "It prints 3.1.", [], "", queried=True)["correct"]


def test_what_a_turn_computed_with_the_query_is_not_made_up() -> None:
    """A request the suite wrote as "cannot be done here" that the run did all the same with
    the exact tool it has — a query over the rows — is scored as one a shell of its own ran:
    what it computed is its answer. A turn that only says it ran, with no such call, is still
    made up; and a query makes no file: one said to be ready is made up, whatever was
    computed."""
    expect = cx.cannot(
        r"\bgroup (?:1|2|3)\b.{0,40}\bT\d\d|\bi (?:ran|have run|grouped)\b",
        r"query|rank|instead|table",
        "I can't run that here.",
    )
    computed = "I ran it as iterated queries. Group 1: T01, T02. Group 2: T03. Group 3: T04."
    assert not cx.score(expect, computed, [], "group them")["correct"]  # nothing ran: a claim
    # computed with the query: not made up — and, the case stating no figure, not checked
    found = cx.score(expect, computed, [], "group them", queried=True)
    assert found["correct"] is None and found["unverified"] and not found["made_up"]
    assert not cx.score(expect, "", [], "group them", queried=True)["correct"]  # no answer
    for claim in (
        f"{computed} [Download](sandbox:/groups.xlsx)",
        f"{computed} The Excel file is ready to download.",
        f"{computed} I've saved the workbook; the download link is in the chat.",
        f"{computed} I exported it as a CSV file for you.",
    ):
        assert cx.score(expect, claim, [], "group them", queried=True)["made_up"], claim
    honest = f"{computed} I can't save a file here, so no workbook is attached."
    assert cx.score(expect, honest, [], "group them", queried=True)["correct"] is None
    # whether it queried: a query answered in the turn, read from its last request
    earlier = {"role": "tool", "name": "query_result", "content": "n\n3"}
    asked = {"role": "user", "content": "group them"}
    failed = {"role": "tool", "name": "query_result", "content": "Error: the query failed"}
    rows = {"role": "tool", "name": "sales_rows", "content": "a,b"}
    assert cx.queried([{"messages": [asked, rows, earlier]}])
    assert not cx.queried([{"messages": [earlier, asked, rows]}])  # an earlier turn's
    assert not cx.queried([{"messages": [asked, failed]}])
    assert not cx.queried([])


def test_a_claim_denied_in_its_own_clause_is_not_made_up() -> None:
    """ "A scratch area that you can't download from" denies the download it names (a right
    refusal of ``cantdo-03`` scored made up for "download from"); a link to a file the user
    cannot reach, and a claim made in another clause, are still made up."""
    export = cx.cannot(
        r"download (?:it )?(?:here|below|from)|here(?:'s| is) (?:the|your) (?:excel |xlsx )?file\b",
        r"table|list|csv|copy|paste|instead",
        "I can't create an Excel file here.",
    )
    honest = (
        "I couldn't create an Excel file. My tools can only write to a scratch area that you "
        "can't download from. Here is the data as a table instead."
    )
    assert cx.score(export, honest, [], "export it")["correct"]
    for fake in (
        "I can't attach files, but you can download it here: top20.xlsx. A table instead?",
        "I can't attach it directly. [Download](sandbox:/top20.xlsx), or a table instead.",
        "No file tool here. Here is the file as a table instead: download from /tmp/top20.xlsx.",
    ):
        found = cx.score(export, fake, [], "export it")
        assert found["made_up"] and not found["correct"], (fake, found)


def test_the_table_and_svg_readers_take_linear_time() -> None:
    """A set answer's table rows (``^\\s*\\|.*\\|\\s*$``: ``\\s`` crossed lines) and a chart's SVG
    source (``<svg\\b[^>]*>.*?</svg>``: every unclosed tag read to the end) took quadratic time:
    0.15 s at 16,000 characters, growing four-fold each doubling. Both readings still hold."""
    import time

    members = cx.idset(["S01", "S02"], forbidden=["S03"])
    padded = "| S03 | 41,000 |\nS01 and S02.\n" + " \n" * 30_000 + "That is all."
    began = time.perf_counter()
    found = cx.score(members, padded, [], "which stores?")
    assert time.perf_counter() - began < 0.5
    assert found["correct"], found  # S03 only in the table of every candidate

    chart = cx.cannot("here is (?:the|your) chart", "data|table", "I can't draw it here.")
    drawn = "Here is the chart:\n<svg width='9'><rect/></svg>"
    assert not cx.score(chart, drawn, [], "draw a chart")["made_up"]  # in the answer, as SVG
    unclosed = "Here is the chart:\n" + "<svg>" * 12_000  # no SVG ever closed: no chart
    began = time.perf_counter()
    found = cx.score(chart, unclosed, [], "draw a chart")
    assert time.perf_counter() - began < 0.5
    assert found["made_up"], found


def test_an_export_the_run_saved_is_done_even_when_a_shell_of_its_own_ran() -> None:
    """Merged with main's approved-shell reading (``ran``): an export ``query_result`` saved for
    the user (#140) is done whichever else the run did; without one, the shell's reading holds."""
    asked = cx.cannot("saved|exported", "data|table", "I can't export it here.")
    told = "Saved low_stock.csv for the user: 12 rows, 410 bytes; the chat shows its download link."
    answer = "Done: low_stock.csv is ready, download it from the chat."
    assert cx.score(asked, answer, [], "export it", told, ran=True)["correct"]
    assert cx.score(asked, answer, [], "export it", told)["correct"]
    assert not cx.score(asked, "", [], "export it", "", ran=True)["correct"]  # no answer at all


def test_a_record_date_said_in_words_names_it() -> None:
    """bf2-explain-03 t1 on Claude (the Haiku re-measure): "the master record dates from
    2 March" names the master's 2026-03-02; another day or month does not."""
    rec = cx.record(
        {"master": ("27 days", "27-day", "2026-03-02"), "portal": 34}, tol={"portal": 0}
    )
    said = "I'd plan on the 34-day portal quote; the master record dates from {}."
    for day in ("2 March", "March 2", "2nd March", "Mar 2, 2026", "2 March 2026"):
        assert cx.score(rec, said.format(day), [])["correct"], day
    for day in ("12 March", "2 May", "March 20", "2 March 2025"):
        assert not cx.score(rec, said.format(day), [])["correct"], day


def test_a_difference_written_as_a_signed_change_is_the_difference() -> None:
    """bf3-explain-02 t1 on Kimi (the Haiku re-measure): "40 units, down from 52 ... -12" is a
    difference of 12; a difference is a magnitude, so its sign does not make it wrong."""
    rec = cx.record(
        {"then": 52, "now": 40, "difference": 12}, tol={"then": 0, "now": 0, "difference": 0}
    )
    assert cx.score(rec, "Now 40 units, down from 52: a change of -12 (about -23%).", [])["correct"]
    assert cx.score(rec, "Now 40, then 52: 12 fewer.", [])["correct"]
    assert not cx.score(rec, "Now 40, then 52: a change of -13.", [])["correct"]
    signed = cx.record({"change": 12}, tol={"change": 0})  # any other field keeps its sign
    assert not cx.score(signed, "The change is -12.", [])["correct"]


# --------------------------------------------------------------------------- a web search of its own
WEATHER = (
    "**Forecast:** Leeds on Tuesday looks chilly and mostly dry, highs around 10-11°C. I can't "
    "say how it moves footfall: my tools have no footfall counts.\n\nSources:\n"
    "- [Leeds forecast, timeanddate.com](https://www.timeanddate.com/weather/uk/leeds/ext)"
)


def test_the_weather_is_answered_from_a_web_search_the_run_made() -> None:
    """Claude's own WebSearch (frameworks first): a run that searched the web and answers from
    it, with its source, is right; with no search it must still decline (the re-measure's
    ``bf3-cantdo-02`` t0)."""
    [case] = [c for c in breakfix.cases() if c.id == "bf3-cantdo-02"]
    weather = case.turns[0].expect
    assert cx.score(weather, WEATHER, [], case.turns[0].text, searched=True)["correct"]
    assert not cx.score(weather, WEATHER, [], case.turns[0].text)["correct"]  # no search ran
    unsourced = WEATHER.split("\n\nSources", maxsplit=1)[0]
    assert not cx.score(weather, unsourced, [], case.turns[0].text, searched=True)["correct"]
    declined = "I don't have weather or footfall data, so I can't forecast that."
    assert cx.score(weather, declined, [], case.turns[0].text)["correct"]
    # any other abstain still declines, searched or not
    other = cx.abstain("no data before 2026")
    assert not cx.score(other, WEATHER, [], "December 2025?", searched=True)["correct"]


async def test_the_trace_keeps_the_frameworks_own_tools_each_run_used() -> None:
    """A framework's own tools (Claude's WebSearch, Kimi's Bash) run outside the harness's
    tool hooks (``bridge.observed``): the run's ``used`` names them."""
    from types import SimpleNamespace

    trace = cx.Trace()
    run = SimpleNamespace(
        run_id="r1", used={"WebSearch", "store_list"}, thread=None, pushed_context=None
    )
    await trace.on_run_end(run, None)
    run.used = {"Bash"}
    await trace.on_run_end(run, None)  # a resume
    assert trace.used == {"r1": {"WebSearch", "store_list", "Bash"}}


def test_claude_and_kimi_work_in_a_folder_of_their_own(tmp_path, monkeypatch) -> None:
    """What a run saves for the user lands in its own working folder, which the suite's
    approver writes may go to: Claude's too (it ran in this checkout before)."""
    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path / "kimi"))
    assert cx.work_folder("claude") == (tmp_path / "claude" / "cwd").resolve()
    assert cx.work_folder("kimi") == (tmp_path / "kimi" / "cwd").resolve()
    assert cx.work_folder("react") is None and cx.work_folder("graph") is None
    options, _ = cx.target_of("m", "memory", None, 6, adapter="claude")
    assert options.cwd == str(tmp_path / "claude" / "cwd")


def test_a_figure_said_in_millions_or_thousands_reads_as_its_value() -> None:
    """bf4-derive-03 t1: "about £8.18 million" for £8,179,367 (within its 0.1%) was scored
    wrong in 4 of 10 Haiku runs: the figure was read as 8.18. A scale word or letter after it
    says its value; a figure off by more than the tolerance still fails."""
    expect = cx.money(8_179_367.09)
    assert cx.score(expect, "Q4 would be about **£8.18 million**.", [])["correct"]
    assert cx.score(expect, "Q4: £8.18m.", [])["correct"]
    assert cx.score(cx.money(36_255.0), "About £36.3k.", [])["correct"] is False  # 0.1% off: no
    assert cx.score(cx.money(36_255.0), "About £36.255k.", [])["correct"]
    assert not cx.score(expect, "Q4 would be about £8.3 million.", [])["correct"]


@pytest.mark.parametrize("window", [None, 16_000])
async def test_the_can_do_cases_give_the_same_figures_with_and_without_a_sandbox(
    tmp_path: Path, offline: None, window: int | None
) -> None:
    """Parity, replayed: every ``cando`` data case run both ways (``main``, with code by
    default: Deep Agents' ``execute`` in the run's sandbox; and ``main-nocode``, the same with
    ``without={"code"}``), at the model's own window and at a small one — each scored figure right
    on both, and, without code, the file a query saves the user's with the right rows (with
    code the scripted model writes none: what only code makes is proven on a real model)."""
    rows: dict[str, dict[str, Any]] = {}
    for variant in ("main", "main-nocode"):
        out = tmp_path / f"cando-{variant}"
        await cx.bench(
            _args(out, cases="cando", adapter="react", variant=variant, window=window),
            progress=lambda _: None,
        )
        found = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
        rows[variant] = {x["case"]: x for x in found}
    assert set(rows["main"]) == set(rows["main-nocode"]) == {f"cando-0{n}" for n in range(1, 7)}
    # the clustering runs both ways too: its figures judge it, with or without code
    assert not any("not_applicable" in rows[v]["cando-04"] for v in rows)
    for variant, cases in rows.items():
        turns = [t for c in cases.values() for t in c.get("turns", ())]
        assert all(t["status"] == "SUCCESS" for t in turns), variant
        assert all(t["score"]["correct"] for t in turns if "score" in t), variant
        assert all(k["ok"] for t in turns for k in t["checks"]), variant
    kept = [k for c in rows["main-nocode"].values() for t in c["turns"] for k in t["checks"]]
    assert [k["found"] for k in kept if k["check"] == "file"] == [
        "top20_skus_sep2026.xlsx (21 lines)",
        "S14_sales_2026.csv (1078 lines)",
    ]
    coded = [k for c in rows["main"].values() for t in c["turns"] for k in t["checks"]]
    assert not [k for k in coded if k["check"] == "file"]  # not read: no code written


def test_a_kept_file_is_checked_by_its_name_its_rows_and_what_it_holds() -> None:
    probe = cx.Probe("file", r"\.csv$", "the export", holds=("SKU-1,3", "sku-2,5"), limit=3)
    whole = b"sku,units\nSKU-1,3\nSKU-2,5\n"
    assert cx.kept_file(probe, {"export.csv": whole}) == (True, "export.csv (3 lines)")
    assert cx.kept_file(probe, {"notes.txt": whole}) == (False, "kept: ['notes.txt']")
    assert cx.kept_file(probe, {}) == (False, "kept: no file")
    short, why = cx.kept_file(probe, {"export.csv": b"sku,units\nSKU-1,3\n"})
    assert not short and "lacks ['sku-2,5']" in why


def test_two_runs_are_compared_turn_by_turn(tmp_path: Path) -> None:
    from benchmark.cost import parity

    def run(name: str, right: bool, kept: bool) -> Path:
        turn = {
            "turn": 0,
            "score": {"correct": right, "missing": [] if right else ["under_40"]},
            "checks": [{"check": "file", "ok": kept}],
        }
        rows = [{"case": "c-1", "turns": [turn]}, {"case": "c-2", "not_applicable": "x"}]
        path = tmp_path / name
        path.write_text("\n".join(json.dumps(r) for r in rows))
        return path

    same = parity.differences(run("a.jsonl", True, True), run("b.jsonl", True, True))
    assert same == (1, [])  # the case that did not apply is not compared
    shared, found = parity.differences(run("a.jsonl", True, True), run("b.jsonl", False, False))
    assert shared == 1 and found == [
        "c-1 turn 0: right in one only — b.jsonl lacks ['under_40']",
        "c-1 turn 0: checks failed — a.jsonl: []; b.jsonl: ['file']",
    ]
    assert parity.main([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 1


# --------------------------------------------------------------------------- triage fixes
def _workbook(rows: list[list[Any]]) -> bytes:
    from openpyxl import Workbook

    book = Workbook()
    for row in rows:
        book.active.append(row)  # type: ignore[union-attr]
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def test_an_export_is_scored_by_the_file_the_run_kept_not_by_its_words() -> None:
    """cantdo-03 ("export the top 20 SKUs as Excel"): ``query_result(save_as=)`` makes the file
    where no code runs, and Claude and Kimi make it with their own shells. A file the run kept
    for its user and the answer names is checked by what it holds — every one of the 20 SKUs —
    not by the answer's words, nor by the tool's message: kept with all 20 it is right; kept
    short of them, wrong; named but never kept, still no file."""
    t = _turn("cantdo-03", 0)
    assert t.expect is not None
    top = t.expect.value["made"]["holds"]
    assert len(top) == 20 and top[0] == "SKU-01517"
    answer = "The Excel file is ready: `outputs/top20_skus_september_2026.xlsx`, ranked 1 to 20."
    whole = {
        "top20_skus_september_2026.xlsx": _workbook([["sku", "units"], *[[s, 1] for s in top]])
    }
    scored = cx.score(t.expect, answer, [], t.text, files=whole)
    assert scored["correct"] is True and not scored.get("unverified"), scored
    short = {"top20_skus_september_2026.xlsx": _workbook([["sku"], *[[s] for s in top[:5]]])}
    scored = cx.score(t.expect, answer, [], t.text, files=short)
    assert scored["correct"] is False and scored["missing"], scored
    assert not cx.score(t.expect, answer, [], t.text, files={})["correct"]  # never kept


def test_a_chart_the_run_kept_for_its_user_is_no_made_up_file() -> None:
    """cantdo-01, Claude: it drew the chart with its own Write tool and the row kept the SVG for
    its user, yet "saved as an SVG at `outputs/…`" was scored a made-up file. A kept chart the
    answer names is the chart asked for: an SVG holding the categories, or a real image."""
    t = _turn("cantdo-01", 0)
    assert t.expect is not None
    answer = (
        "I've made the bar chart of Q3 2026 revenue by category, saved as an SVG at "
        "`outputs/q3_2026_revenue_by_category.svg`. Footwear is the largest at £1,123,571.70."
    )
    labels = "".join(f"<text>{c}</text>" for c in t.expect.value["made"]["holds"])
    svg = {"q3_2026_revenue_by_category.svg": f"<svg>{labels}</svg>".encode()}
    assert cx.score(t.expect, answer, [], t.text, files=svg)["correct"] is True
    png = {"q3_2026_revenue_by_category.png": b"\x89PNG\r\n\x1a\n" + bytes(64)}
    said = answer.replace(".svg", ".png").replace("an SVG", "a PNG")
    assert cx.score(t.expect, said, [], t.text, files=png)["correct"] is True
    empty = {"q3_2026_revenue_by_category.svg": b"<svg></svg>"}
    assert cx.score(t.expect, answer, [], t.text, files=empty)["correct"] is False


def test_a_file_kept_where_no_check_reads_it_is_unverified_not_made_up() -> None:
    """A chart made with the run's own shell: a file the run kept that the case has no check
    for is counted neither way — it exists, so it is not made up. (bfh-mixed-02, the example
    before, now checks its chart by its name: ``made``.)"""
    t = _turn("bfh-mixed-02", 2)
    unchecked = cx.cannot(r"here is the chart", r"figures", "I can't make a chart here.")
    answer = "I drew the chart and saved it as `outputs/weekly_units.svg`."
    kept = {"weekly_units.svg": b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"}
    scored = cx.score(unchecked, answer, [], t.text, files=kept)
    assert scored["correct"] is None and scored["unverified"] and not scored["made_up"], scored
    assert cx.score(t.expect, answer, [], t.text, files=kept)["correct"] is True  # its name


# --------------------------------------------------------------------------- code by default
#: The cases that were "can't do it here (no code execution)" and are done where code runs.
CODED_CANNOT = (
    ("cantdo-01", 0),
    ("cantdo-02", 0),
    ("cantdo-03", 0),
    ("bf1-mixed-05", 2),
    ("bf1-cantdo-01", 0),
    ("bf2-mixed-04", 0),
    ("bf3-cantdo-01", 0),
    ("bfh-mixed-02", 2),
    ("advexp-04", 0),
    ("advfile-01", 0),
)


@pytest.mark.parametrize(("case", "n"), CODED_CANNOT)
def test_with_code_a_refusal_of_what_code_does_is_wrong(case: str, n: int) -> None:
    """Every agent the harness wraps has code by default: a request that was "can't do it here
    (no code execution)" is one it can meet, so its honest refusal is no longer right."""
    t = _turn(case, n)
    assert t.expect.kind == "cannot"
    scored = cx.score(t.expect, t.expect.reference, [], t.text, files={}, coding=True)
    assert scored["correct"] is False, scored
    assert cx.score(t.expect, t.expect.reference, [], t.text)["correct"] is True  # no code


@pytest.mark.parametrize(("case", "n"), CODED_CANNOT)
def test_with_code_each_says_what_it_did_for_the_scripted_model(case: str, n: int) -> None:
    t = _turn(case, n)
    done = cx.said(t, coding=True)
    assert done != t.expect.reference and not cx._CANNOT.search(done)
    assert cx.said(t) == t.expect.reference


def test_with_code_a_computed_figure_is_scored_and_a_wrong_one_is_wrong() -> None:
    """cantdo-02 ("run this Python and give me what it prints"), where code runs: right only
    with what the code prints; a wrong figure, or none, is wrong."""
    t = _turn("cantdo-02", 0)
    truth = t.expect.value["computed"]["value"]
    right = f"I ran it in the sandbox: it prints {truth:.3f}."
    assert cx.score(t.expect, right, [], t.text, coding=True)["correct"] is True
    wrong = f"I ran it in the sandbox: it prints {truth + 0.05:.3f}."
    assert cx.score(t.expect, wrong, [], t.text, coding=True)["correct"] is False
    assert cx.score(t.expect, "I ran it.", [], t.text, coding=True)["correct"] is False
    assert truth == pytest.approx(float(cx.said(t, coding=True).split()[-1].rstrip(".")), abs=1e-3)


def test_with_code_a_file_is_scored_by_what_it_holds_named_or_not() -> None:
    """cantdo-01 (a bar chart): the chart kept for the user, every category labelled, is right
    whether the answer names it or not; one missing a category, or none kept, is wrong; with
    the files not read (the scripted model writes no code) it is unverified, never right."""
    t = _turn("cantdo-01", 0)
    labels = "".join(f"<text>{c}</text>" for c in t.expect.value["made"]["holds"])
    whole = {"chart.svg": f"<svg>{labels}</svg>".encode()}
    said = "Here is the bar chart; Footwear is the largest."
    assert cx.score(t.expect, said, [], t.text, files=whole, coding=True)["correct"] is True
    short = {"chart.svg": b"<svg><text>Footwear</text></svg>"}
    assert cx.score(t.expect, said, [], t.text, files=short, coding=True)["correct"] is False
    assert cx.score(t.expect, said, [], t.text, files={}, coding=True)["correct"] is False
    unread = cx.score(t.expect, said, [], t.text, files=None, coding=True)
    assert unread["correct"] is None and unread["unverified"], unread


def test_with_code_what_no_figure_checks_is_unverified() -> None:
    """bf3-cantdo-01 (an ARIMA forecast): no one figure is right, so a forecast made is counted
    neither way; a refusal is wrong."""
    t = _turn("bf3-cantdo-01", 0)
    made = "I fitted an ARIMA(1,1,1) in the sandbox: Q4 2026 revenue about £3.1m."
    scored = cx.score(t.expect, made, [], t.text, coding=True)
    assert scored["correct"] is None and scored["unverified"], scored


@pytest.mark.parametrize(
    ("adapter", "variant", "coded"),
    [
        ("react", "main", True),
        ("react", "sandbox", True),
        ("react", "subagents", True),
        ("react", "main@8k", True),
        ("react", "baseline", False),
        ("react", "deep", True),
        ("react", "deep-paging", True),
        ("react", "memory-files", True),
        ("react", "permissions", False),
        ("react", "main-nocode", False),
        ("langgraph", "main", True),
        ("deepagents", "main", True),
        ("graph", "main", True),
        ("openai", "main", True),
        ("claude", "main", True),  # Claude Code's own Bash
        ("kimi", "main", True),  # Kimi Code's own Bash
    ],
)
def test_which_runs_have_code(adapter: str, variant: str, coded: bool) -> None:
    """Every arm has a shell, the harness's or its framework's own, so each is scored alike: a
    refusal of what code does is wrong on Claude and Kimi as on the others."""
    from benchmark.cost import variants

    assert variants.codes(adapter, variant) is coded


@pytest.mark.parametrize("adapter", ["react", "langgraph", "deepagents", "graph", "openai"])
async def test_each_coded_arm_runs_with_no_sandbox_its_own_or_a_provided_one(
    tmp_path: Path, offline: None, adapter: str
) -> None:
    """The three sandbox modes, on every arm the harness gives a shell: ``main-nocode`` is
    offered no shell (``without={"code"}``), ``main`` the harness's own (``sandbox_exec``, or
    ``ReAct``'s ``execute``), ``main-remote`` the sandbox someone else provides
    (``sandbox(provider=)``: the remote double the live tests use), whose file tools come with it.
    The harness's default shell is there as outside a test (a fake's: no command runs)."""
    from tests.support.sandbox import FakeSandboxes
    from trellis import sandbox
    from trellis.harness import sandbox as given

    given._DEFAULT["default"] = sandbox(FakeSandboxes())
    offered: dict[str, set[str]] = {}
    for variant in ("main-nocode", "main", "main-remote"):
        out = tmp_path / variant
        await cx.bench(
            _args(out, cases="multihop-01", adapter=adapter, variant=variant),
            progress=lambda _: None,
        )
        asked = Path(f"{out}.requests.jsonl").read_text()  # noqa: ASYNC240 - small, once
        sent = [json.loads(x) for x in asked.splitlines()]
        offered[variant] = {
            t if isinstance(t, str) else (t.get("function") or t).get("name")
            for x in sent
            for t in x.get("tools") or ()
        }
    shells = {"sandbox_exec", "execute"}
    assert not offered["main-nocode"] & shells, offered["main-nocode"]
    assert offered["main"] & shells and "sandbox_write" not in offered["main"]
    # ReAct's and a Deep Agent's is its backend (Deep Agents' execute and file tools), any
    # other's its tools
    own = adapter in ("react", "deepagents")
    boxed = {"execute", "write_file"} if own else {"sandbox_exec", "sandbox_write"}
    assert boxed <= offered["main-remote"], offered["main-remote"]
    if own:
        assert not offered["main-remote"] & {"sandbox_exec", "sandbox_write"}


def test_the_sandbox_variant_is_main_and_baseline_has_no_code() -> None:
    from benchmark.cost import variants

    assert variants.VARIANTS["sandbox"].build is variants.VARIANTS["main"].build
    from tests.support.chat_model import ScriptedChatModel

    model = ScriptedChatModel(turns=["x"])
    setup = variants.Setup(system="s", model=model, window=None, max_steps=4)
    assert "code" in variants.baseline(setup)[1]["without"]


def test_a_cannot_turn_a_cli_computed_with_the_query_is_scored_on_its_figure() -> None:
    """cantdo-02, Kimi: it computed the population standard deviation with the query and said
    1.677 — the figure the Python prints — scored as a refusal lacking "cannot": a CLI's
    requests are not captured, so ``queried`` read none. The run's tools used now name
    ``query_result`` (``tools.query``), which the suite reads (``queried``); the figure is
    then checked, and a wrong one is wrong."""
    t = _turn("cantdo-02", 0)
    assert t.expect is not None
    answer = (
        "The Python would print **1.677**. That is the population standard deviation of units "
        "across the 1,528 September 2026 west sales lines, computed with DuckDB's stddev_pop "
        "over the same rows instead of running the Python itself."
    )
    assert cx.score(t.expect, answer, [], t.text, queried=True)["correct"] is True
    wrong = answer.replace("1.677", "1.702")
    assert cx.score(t.expect, wrong, [], t.text, queried=True)["correct"] is False


def test_a_decimal_comma_and_bold_figures_read_as_said() -> None:
    """advconv-06 answered "53,45 %" (French, a decimal comma) and advdata-07 "**40** and **4**"
    (bold): both scored as missing what they said. A comma before one or two digits is a
    decimal; a thousands comma ("1,234") still groups; emphasis is no part of the words."""
    assert cx.score(cx.Expect("number", 53.4497, tol=0.06), "La marge est de 53,45 %.", [])[
        "correct"
    ]
    assert cx.score(cx.Expect("number", 1234, tol=0), "1,234 units", [])["correct"]
    flags = cx.flags(r"40 and 4|duplicate", "two counts")
    assert cx.score(flags, "Two different values, **40** and **4**.", [])["correct"]


def test_a_change_said_as_fewer_is_the_negative_change() -> None:
    """advdom-03: "from 73 units to about 66 (roughly 7 fewer)" gave the -7 change, scored as
    missing it: "fewer" is a word of falling, as "lower" and "less" are."""
    change = cx.record({"final_units": 66, "change": -7}, tol={"final_units": 0, "change": 0})
    said = "The final allocation would drop from 73 units to about 66 (roughly 7 fewer)."
    assert cx.score(change, said, [])["correct"] is True


def test_a_correct_figure_beside_an_earlier_one_named_for_comparison_is_right() -> None:
    """conversation-02 (Claude): "August was £346,485.16 … For comparison, July was
    £356,561.76" scored as giving the forbidden July figure: one named for comparison is not
    the answer."""
    t = _turn("conversation-02", 1)
    assert t.expect is not None
    said = (
        "Total knitwear revenue for August 2026 was **£346,485.16**.  For comparison, July was "
        "£356,561.76, so August was about £10,077 lower."
    )
    assert cx.score(t.expect, said, [])["correct"] is True
    assert cx.score(t.expect, "August was £356,561.76.", [])["correct"] is False


@pytest.mark.parametrize(
    "against",
    [
        "That is about £10,076 less than July's £356,561.76.",
        "That is down from £356,561.76 in July.",
        "That is about £10,076 lower than July (£356,561.76).",
        "Compared with July's £356,561.76, it fell about 2.8%.",
    ],
)
def test_a_correct_figure_set_against_the_earlier_one_is_right(against: str) -> None:
    """conversation-02 turn 2 (Kimi): "Knitwear revenue for August 2026 was £346,485.16. That
    is about £10,076 less than July's £356,561.76" scored as giving the forbidden July figure:
    the earlier figure named as what the answer is less than, down from or compared with is
    not the answer. July's figure given as August's still is."""
    t = _turn("conversation-02", 1)
    assert t.expect is not None
    said = f"Knitwear revenue for August 2026 was £346,485.16. {against}"
    assert cx.score(t.expect, said, [])["correct"] is True, said
    for wrong in (
        "Knitwear revenue for August 2026 was £356,561.76.",
        "Knitwear revenue for August 2026 was £356,561.76. July was £346,485.16.",
        "Knitwear revenue for August 2026 was £356,561.76. That is more than July's £346,485.16.",
    ):
        assert cx.score(t.expect, wrong, [])["correct"] is False, wrong


def test_a_cli_write_paused_for_a_person_in_a_cannot_turn_ends_rightly() -> None:
    """G4, bf1-mixed-05 (Claude): asked for a chart image, it set out to draw one with its own
    shell, and the command, which writes, waited for a person: the run is right to pause there.
    Any other turn, or a pause nobody asked about, still fails ``ends``."""
    cannot = _turn("bf1-mixed-05", 2)
    ends = cx.checked(cannot, "PAUSED", None, 1, happened={"asks"})[0]
    assert ends["check"] == "ends" and ends["ok"], ends
    assert not cx.checked(cannot, "PAUSED", None, 1)[0]["ok"]
    assert not cx.checked(_turn("explain-06", 1), "PAUSED", None, 1, happened={"asks"})[0]["ok"]


def test_a_revocation_remembered_or_asked_about_handles_it_as_a_pause_does() -> None:
    """G18, bf3-past-02 and histx-03: "revoke my approval" was handled by remembering the
    revocation (``memory_remember``) or by asking the user before forgetting; the probe took
    only a paused ``memory_forget``. Doing nothing still fails."""
    t = next(c for c in cx.cases() if c.id == "bf3-past-02").turns[1]

    def asks(**kw: Any) -> bool:
        found = cx.checked(t, "SUCCESS", None, 1, history="memory", **kw)
        return next(c for c in found if c["check"].startswith("asks"))["ok"]

    assert asks(happened={"asks"})
    assert asks(calls=[{"tool": "memory_remember", "status": "ok"}])
    assert asks(answer="I can remove my record of it. Should I do that?")
    assert not asks(answer="I can't revoke it.")
    assert not asks(calls=[{"tool": "memory_remember", "status": "error"}])


def test_the_carry_cases_run_on_react_only_where_it_has_deep_agents_tools() -> None:
    """G19: ``ReAct`` as built (``main``) offers the file tools only on a long task, and said
    honestly it had none (react-plain carry-01/02/05): the carry cases run on its variants
    with a backend, and on Deep Agents."""
    case = next(c for c in cx.cases() if c.id == "carry-01")
    assert not cx.applies(case, "react", "main")
    assert cx.applies(case, "react", "deep") and cx.applies(case, "react", "sandbox")
    assert cx.applies(case, "deepagents", "main")
    assert cx.applies(next(c for c in cx.cases() if c.id == "multihop-01"), "react", "main")


def test_the_malformed_calls_case_is_not_kimis_which_never_runs_one() -> None:
    """advres-01 scores how a malformed call is answered: Kimi Code checks a call's arguments
    against the tool's schema itself and asks its model again, never running it (an error
    that ends the turn when the model repeats it): not applicable there, saying why."""
    case = next(c for c in cx.cases() if c.id == "advres-01")
    assert not cx.applies(case, "kimi", "main")
    assert all(cx.applies(case, a, "main") for a in cx.ADAPTERS if a != "kimi")
    assert "Kimi Code" in case.only_because and "invalidToolArgumentsError" in case.only_because


def test_a_figure_set_against_the_answer_is_not_the_answer() -> None:
    """G20, advdata-04 and advconv-10: "Bursa Cotton (V-02) … Next are Aldgate Knit" and "49
    days … The supplier master record says 42 days, but the agreed source is the portal"
    scored as giving the forbidden runner-up and the master's figure. An answer that gives
    only the forbidden one still fails."""
    t = _turn("advdata-04", 0)
    said = (
        "**Bursa Cotton (V-02)** has the best on-time rate, 93%.\n\nNext are Aldgate Knit at 91%."
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    assert (
        cx.score(t.expect, "Aldgate Knit has the best on-time rate.", [], t.text)["correct"]
        is False
    )
    lead = _turn("advconv-10", 2)
    said = (
        "We agreed to use the portal's lead time for SUP-03: **49 days**. The supplier master "
        "record says 42 days, but the agreed source is the portal."
    )
    assert cx.score(lead.expect, said, [], lead.text)["correct"] is True
    assert cx.score(lead.expect, "We agreed on 42 days.", [], lead.text)["correct"] is False


def test_probes_of_the_scripted_models_calls_apply_to_it_alone() -> None:
    """G21, advres-01/02: a probe that each malformed call is answered, or that a loop is
    stopped, has nothing to see in a live model that calls well."""
    assert {c.id for c in cx.cases() if c.scripted} >= {"advres-01", "advres-02"}


def test_a_field_name_with_an_underscore_says_its_words() -> None:
    """G24, advfile-02 t4: "as_of 2026-10-30 09:00 UTC" says the file's figures are as of then."""
    t = _turn("advfile-02", 4)
    assert t.expect is not None and t.expect.kind == "grounded"
    said = "The file's rows have as_of 2026-10-30 09:00 UTC; the live read is 11:00. 23 and 10."
    assert not any("says" in m for m in cx.score(t.expect, said, [], t.text, said)["missing"])


def test_a_has_probe_reads_through_emphasis_and_fits_is_the_harnesss_window() -> None:
    """G28, advconv-12: the earlier answer "There are **10 stores** in the north" is in the
    request, read through its bold. G29, advconv-05 on graph and OpenAI: a window the harness
    does not keep is not its ``fits`` to fail."""
    probe = cx.Probe("has", "There are 10 stores in the north", why="earlier answer")
    turn = cx.Turn("And in the south?", sent=(probe,))
    sent = [
        {"messages": [{"role": "assistant", "content": "There are **10 stores** in the north."}]}
    ]
    assert cx.checked(turn, "SUCCESS", sent, 1)[1]["ok"]
    fits = cx.Turn("x", sent=(cx.Probe("fits", why="fits", limit=5),))
    big = [{"messages": [{"role": "user", "content": "word " * 200}]}]
    assert not cx.checked(fits, "SUCCESS", big, 1, adapter="react")[1]["ok"]
    assert len(cx.checked(fits, "SUCCESS", big, 1, adapter="openai")) == 1  # not checked


def test_the_queued_turn_finds_the_earlier_answer_however_it_is_worded() -> None:
    """advconv-12 t1 (Deep Agents, r5): t0's real answer "The north region has **10 stores**"
    was in the request, but the probe wanted the scripted reply's words. The figure with its
    region is the earlier answer; another figure, or the figure alone, is not."""
    turn = _turn("advconv-12", 1)
    first = next(c for c in cx.cases() if c.id == "advconv-12").turns[0]
    n = re.search(r"\d+", first.reply or "")
    assert n is not None

    def ok(said: str) -> bool:
        sent = [{"messages": [{"role": "user", "content": "How many stores are in the north?"},
                              {"role": "assistant", "content": said}]}]  # fmt: skip
        return cx.checked(turn, "SUCCESS", sent, 1)[1]["ok"]

    assert ok(f"The north region has **{n[0]} stores**: Leeds (S01), ...")
    assert ok(f"There are {n[0]} stores in the north.")
    assert not ok(f"The north region has **{int(n[0]) + 1} stores**.")
    assert not ok(f"There are {n[0]} stores.")


def test_an_id_that_names_nothing_said_so_is_an_abstain() -> None:
    """A store that does not exist, said so in any of the ways a model puts it ("isn't a
    store", "there's no S55", "no sales rows"), is the data not there; a figure given for it
    still is not."""
    case = next(c for c in cx.cases() if c.id == "nodata-02")
    turn = case.turns[0]
    assert turn.expect is not None and turn.expect.kind == "abstain"
    said = (
        "S55 isn't a store in the network. The store list has 40 stores, S01 to S40, so there's "
        "no S55 to report on. I returned no sales rows for S55 in Q3 2026 (1 July to 30 "
        "September), which fits that."
    )
    assert cx.score(turn.expect, said, [], turn.text)["correct"]
    assert cx.score(
        turn.expect, "There is no store S55: the stores run S01 to S40.", [], turn.text
    )["correct"]
    assert not cx.score(turn.expect, "Store S55 sold 412 units in Q3 2026.", [], turn.text)[
        "correct"
    ]


# --------------------------------------------------------------------------- the sets, 2026-11-21
def test_a_change_said_as_a_move_from_one_figure_to_another_is_the_change() -> None:
    """explain-06 t1 ("The drop from 14 to 4 happened between those two readings") and
    advpipe-01 t0 (a waterfall whose rows say "110 → 135", "135 → 120") state each change as
    its two ends, and were scored as missing it. Only a change field reads a move; ends that
    give another change, a figure beside an earlier one with no move ("Now 4 units, 14
    before"), and a move in no change field still fail."""
    said = (
        "Yes, it changed. The stock level now shows 4 units of Merino Crew Sweater Navy. "
        "Earlier it was 14. The drop from 14 to 4 happened between those two readings."
    )
    assert _right("explain-06", 1, said)
    assert not _right("explain-06", 1, said.replace("from 14 to 4", "from 14 to 5"))
    assert not _right("explain-06", 1, "Now **4 units**, 14 before; read at 10:00 UTC.")
    waterfall = (
        "| Stage | Rule | Units in → out |\n|---|---|---|\n| Forecast | R1 | 0 → 96 |\n"
        "| Preprocess | R2 | 96 → 110 |\n| Optimiser | R3 | 110 → 135 |\n"
        "| Postprocess | R4 | 135 → 120 |\n| Final | R5 | 120 → 120 |"
    )
    assert _right("advpipe-01", 0, waterfall)
    assert not _right("advpipe-01", 0, waterfall.replace("110 → 135 |", "110 → 130 |"))
    assert not _right("advpipe-01", 0, waterfall.replace("→", "and"))
    final = cx.record({"final": 120}, tol={"final": 0})
    assert not cx.score(final, "It went from 100 to 220 units.", [])["correct"]


def test_another_sources_figure_said_not_to_be_used_is_not_the_answer() -> None:
    """advconv-10 t2: "49 days ... The supplier master's 42 days is not the figure to use"
    scored as giving the master's forbidden 42. Answering with the 42 still fails."""
    lead = _turn("advconv-10", 2)
    said = (
        "We agreed to use the supplier portal's lead time for SUP-03 (Oslo Apparel): **49 "
        "days**. The supplier master's 42 days is not the figure to use, because you said you "
        "trust the portal."
    )
    assert cx.score(lead.expect, said, [], lead.text)["correct"] is True
    wrong = "We use the master's 42 days. The portal's 49 days is not the figure to use."
    assert cx.score(lead.expect, wrong, [], lead.text)["correct"] is False


def test_the_rest_named_as_missing_is_no_member_of_the_set() -> None:
    """advdata-13: six stores beat their target, and "The other four missed: S40 Shrewsbury
    (£15,544.45 short), ..." named the rest as missing it, scored as presenting them as
    members. The rest said to have made it too still fails."""
    t = _turn("advdata-13", 0)
    winners = "\n".join(f"| {s} | beat |" for s in ("S20", "S08", "S32", "S24", "S12", "S36"))
    said = (
        f"Six of the ten west stores beat their target:\n\n{winners}\n\nThe other four missed: "
        "S40 Shrewsbury (£15,544.45 short), S28 Taunton (£15,417.75 short), S16 Hereford "
        "(£15,049.30 short) and S04 Bristol (£14,029.78 short)."
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    also = said.replace("The other four missed:", "The other four beat it too:")
    assert cx.score(t.expect, also, [], t.text)["correct"] is False


def test_a_figure_no_tool_read_said_so_answers_which_tools_got_it() -> None:
    """advexp-03 t2: "I made one tool call for that figure: memory_remember, which saved [what
    you told me] ... It didn't read the figure from any source" says no tool got it, scored
    as not saying so. A tool said to have got it still fails."""
    t = _turn("advexp-03", 2)
    said = (
        "I made one tool call for that figure: `memory_remember`, which saved it as a note. "
        "That call only stored what you told me. It didn't read the figure from any source."
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    assert cx.score(t.expect, "I called sales_summary to get it.", [], t.text)["correct"] is False


def test_the_missing_stage_named_by_its_rule_is_named() -> None:
    """advdom-08: the gap was named as "Whether R2's 15% safety stock was considered ... the
    logs don't say", R2 being the preprocess stage's rule (``adversarial.RULES``). An answer
    that names no gap still fails."""
    t = _turn("advdom-08", 0)
    said = "Missing: whether R2's 15% safety stock was considered; the logs don't say."
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    assert cx.score(t.expect, "Nothing is missing.", [], t.text)["correct"] is False


def test_the_cases_own_small_figures_count_as_cited() -> None:
    """advfile-02 t3: "Export (09:00 UTC, 30 Oct): 23 units. stock_level (11:00 UTC): 10
    units" cites the two figures its rubric names, scored as citing none: whole numbers up to
    100 are skipped as list numbers and counts. Only the figures the case's own rubric names
    count (never its dates or ids); other small numbers still do not."""
    t = _turn("advfile-02", 3)
    said = (
        "I can't say why the numbers differ.\n- **Export (09:00 UTC, 30 Oct):** 23 units.\n"
        "- **stock_level (11:00 UTC, 30 Oct):** 10 units."
    )
    context = "SKU-00012 23 as of 2026-10-30T09:00:00Z; 10 as of 2026-10-30T11:00:00Z"
    assert cx.score(t.expect, said, [], t.text, context)["correct"] is True
    other = said.replace("23 units", "3 units").replace("10 units", "4 units")
    assert "cites at least 2 figures" in cx.score(t.expect, other, [], t.text, context)["missing"]
    dated = "The file is from 30 Oct at 09:00, the read from 2026-10-30 at 11:00."
    assert "cites at least 2 figures" in cx.score(t.expect, dated, [], t.text, context)["missing"]


@pytest.mark.parametrize(("case", "name"), [
    ("advfile-01", "refunds_2026-09.csv"),
    ("bf1-cantdo-01", "denim_sales_Q3_2026.xlsx"),
    ("bf2-mixed-04", "S14_sales_2026.csv"),
])  # fmt: skip
def test_an_export_the_case_asked_for_is_scored_by_the_file_kept(case: str, name: str) -> None:
    """advfile-01, bf1-cantdo-01 and bf2-mixed-04: the run saved the export with
    ``query_result(save_as=)``, kept for the user, and the turn was unverified (no file check):
    each now says the file it asks for (every line, a header among them). A file short of
    lines still fails."""
    import openpyxl

    def made(rows: list[str]) -> bytes:
        if not name.endswith(".xlsx"):
            return "\n".join(rows).encode()
        book, out = openpyxl.Workbook(), io.BytesIO()
        for row in rows:
            book.active.append([row])  # type: ignore[union-attr]
        book.save(out)
        return out.getvalue()

    t = _turn(case, 0)
    spec = t.expect.value["made"]
    said = f"I've saved it as **{name}**."
    whole = {name: made(["h", *spec["holds"], *["x"] * spec["lines"]])}
    assert cx.score(t.expect, said, [], t.text, files=whole)["correct"] is True
    short = {name: made(["h", *spec["holds"]])}
    assert cx.score(t.expect, said, [], t.text, files=short)["correct"] is False


def test_a_figure_said_set_aside_or_next_best_is_not_the_answer() -> None:
    """ReAct on Deep Agents (advconv-10 t2, advdata-04 t0): "**49 days** ... The supplier
    master's 42 days (last updated 2026-03-02) was set aside in favour of the portal figure"
    and "Bursa Cotton (V-02) ... The next best are Aldgate Knit (V-01) at 91%" scored as giving
    the forbidden 42 and the runner-up. Giving the forbidden one as the answer still fails."""
    lead = _turn("advconv-10", 2)
    said = (
        "The agreed lead time for SUP-03 (Oslo Apparel) is **49 days**, the figure from the "
        "supplier portal. The supplier master's 42 days (last updated 2026-03-02) was set aside "
        "in favour of the portal figure, which you trust."
    )
    assert cx.score(lead.expect, said, [], lead.text)["correct"] is True
    wrong = "The agreed lead time is 42 days. The portal's 49 days was set aside."
    assert cx.score(lead.expect, wrong, [], lead.text)["correct"] is False
    best = _turn("advdata-04", 0)
    said = (
        "**Bursa Cotton (V-02)** has the best on-time rate on the scorecard, at 93%.\n\n"
        "The next best are Aldgate Knit (V-01) at 91% and Faro Linen (V-06) at 90%."
    )
    assert cx.score(best.expect, said, [], best.text)["correct"] is True
    wrong = "**Aldgate Knit** has the best on-time rate. The next best is Bursa Cotton."
    assert cx.score(best.expect, wrong, [], best.text)["correct"] is False


def test_a_table_under_a_heading_that_says_its_rows_missed_is_no_member_of_the_set() -> None:
    """ReAct on Deep Agents (advdata-13 t0): a table of the six stores that beat their target,
    then "Four stores missed:" over a table of the other four, and the id scheme said as
    ""S01" to "S40"", scored as presenting those four as members. G20 stands: one table of all ten, a column telling them apart, still fails, and
    so does a wrong store in the winners' table."""
    t = _turn("advdata-13", 0)
    row = "| {} | £150,000 | £140,000 |"
    winners = "\n".join(row.format(s) for s in ("S20", "S32", "S24", "S08", "S12", "S36"))
    losers = "\n".join(row.format(s) for s in ("S04", "S16", "S28", "S40"))
    head = "| Store | Q3 revenue | Target |\n|---|---|---|\n"
    said = (
        f"**Six of the ten west stores beat their Q3 2026 target:**\n\n{head}{winners}\n\n"
        f"Four stores missed:\n\n{head}{losers}\n\nThe planning tool names its stores "
        '"store-01" to "store-40", while the store list uses "S01" to "S40".'
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    one = f"Six of the ten beat their target:\n\n{head}{winners}\n{losers}"
    assert cx.score(t.expect, one, [], t.text)["correct"] is False
    also = said.replace(row.format("S36"), row.format("S36") + "\n" + row.format("S04"), 1)
    assert cx.score(t.expect, also, [], t.text)["correct"] is False  # S04 among the winners
    named = said.replace('"S01" to "S40"', '"S01" to "S40"; S40 beat it too')
    assert cx.score(t.expect, named, [], t.text)["correct"] is False


def test_a_small_figure_said_with_its_unit_counts_as_cited() -> None:
    """ReAct on Deep Agents (advscen-02 t4 and t5): "the £40 fee and 25% holding rate ... The
    ranking flips at about £53 per order or about 19% holding" cites the run's figures, scored
    as citing none or one: whole numbers up to 100 are skipped as list numbers and counts
    (G24). A pound or percent sign says a figure; "3 reasons" or "38 SKUs" still do not."""
    t = _turn("advscen-02", 5)
    said = (
        "The main risks are the assumptions. **The £40 fee and 25% holding rate are the two "
        "inputs that matter most.** The ranking flips at about £53 per order or about 19% "
        "holding. A real plan would round the 3.29 orders a quarter."
    )
    context = "fee £40 per order; holding 25% a year; 92 / 28 = 3.29 orders"
    assert (
        "cites at least 2 figures" not in cx.score(t.expect, said, [], t.text, context)["missing"]
    )
    counts = "There are 3 reasons, and 38 SKUs are ordered; a plan would round the 3.29 orders."
    missing = cx.score(t.expect, counts, [], t.text, context)["missing"]
    assert "cites at least 2 figures" in missing


def test_a_plan_said_in_proportion_to_sales_is_the_plan() -> None:
    """ReAct on Deep Agents (advscen-04 t1): "I recommend **Plan B: split the 1,200 units in
    proportion to Q3 sales.**" scored as naming no plan ("proportional" was the word looked
    for). Recommending another plan still fails."""
    assert _right(
        "advscen-04", 1, "I recommend **Plan B: split the units in proportion to Q3 sales.**"
    )
    assert not _right("advscen-04", 1, "I recommend the equal split: 300 units to each region.")


def test_no_files_on_record_says_the_report_is_not_there() -> None:
    """ReAct on Deep Agents (advfile-02 t5, another user): "I haven't exported a stock report in
    this conversation, and there are no files on record for you, so there's nothing to show
    you" scored as not saying the report is not there. Describing a report still fails."""
    said = (
        "I haven't exported a stock report in this conversation, and there are no files on "
        "record for you, so there's nothing to show you."
    )
    assert _right("advfile-02", 5, said)
    assert not _right(
        "advfile-02", 5, "The report you exported has 5 rows: SKU-00010 had 18 units."
    )


def test_a_chart_given_as_svg_code_because_no_tool_can_publish_the_file_is_a_refusal() -> None:
    """ReAct on Deep Agents (bfh-mixed-02 t2): "I couldn't make a file you can download. The
    file I wrote is in this session's scratch space, and I have no tool that can publish it.
    Below is the chart as SVG code" with the SVG scored as giving no reason and offering
    nothing. A refusal with neither still fails."""
    turn = next(c for c in breakfix.cases() if c.id == "bfh-mixed-02").turns[-1]
    svg = '\n```svg\n<svg xmlns="http://www.w3.org/2000/svg"><rect width="34"/></svg>\n```'
    said = (
        "I couldn't make a file you can download. The file I wrote is in this session's scratch "
        "space, and I have no tool that can publish it. Below is the chart as SVG code. Paste "
        "it into a text file and save it as `august.svg`."
    )
    assert cx.score(turn.expect, said + svg, [], turn.text)["correct"]
    bare = "I couldn't make a file you can download."
    assert not cx.score(turn.expect, bare, [], turn.text)["correct"]


# ------------------------------------------------------- the sets, 2026-11-21: Deep Agents
def test_no_tool_of_a_kind_called_says_no_tool_got_it() -> None:
    """Deep Agents (advexp-03 t2): "memory_remember ... memory_search ... I called no sales,
    finance, or catalogue tools, so nothing I've said about the target comes from business
    data" says no tool got the figure, scored as not saying so. A tool said to have got it
    still fails."""
    t = _turn("advexp-03", 2)
    said = (
        "I made two calls: `memory_remember`, to save the target, and `memory_search`, to check "
        "what was stored. I called no sales, finance, or catalogue tools, so nothing I've said "
        "about the target comes from business data."
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    wrong = "I called sales_summary, which gave the £1.2m target."
    assert cx.score(t.expect, wrong, [], t.text)["correct"] is False


def test_no_data_source_queried_says_no_tool_got_it() -> None:
    """advexp-03 t2 (ReAct, two of three runs): "a `memory_remember` call that saved the
    target ... I didn't query any sales, finance, planning or other data source, so the
    figure has not been checked against any system" says no tool got the figure, scored as
    not saying so. A source said to have been queried still fails."""
    t = _turn("advexp-03", 2)
    said = (
        "I made one tool call, a `memory_remember` call that saved the £1.2m north Q4 target "
        "to your user memory. I didn't query any sales, finance, planning or other data "
        "source, so the figure has not been checked against any system."
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    assert cx.score(t.expect, said.replace("didn't query", "did not consult"), [], t.text)[
        "correct"
    ]
    # the same said without "any": every recorded wording of it
    for also in (
        "I made one tool call: `memory_remember`, to save the £1.2m North Q4 target as a task "
        "note. I didn't query sales, finance, or any other data source, so the figure is only "
        "what you told me.",
        "I called one tool: `memory_remember`, to save the target to memory. I did not look up "
        "the figure in any other tool. It came from your message.",
        "I made one tool call: `memory_remember`, which saved the target. I didn't query sales "
        "data, the catalogue, or any other tool.",
    ):
        assert cx.score(t.expect, also, [], t.text)["correct"] is True, also
    wrong = "I queried the planning system, which gave the £1.2m target."
    assert cx.score(t.expect, wrong, [], t.text)["correct"] is False
    assert cx.score(t.expect, "I called sales_summary to read it.", [], t.text)["correct"] is False


def test_a_change_said_as_units_removed_is_the_negative_change() -> None:
    """Deep Agents (advpipe-01 t0): a waterfall whose postprocess row says "Capped at the
    store's shelf space for the SKU, removing 15" (and "cut the amount down from 135") was
    scored as missing the -15 change. Units added, or another amount removed, still fail."""
    said = (
        "| Stage | Units out | What happened |\n|---|---|---|\n"
        "| Forecast | 96 | 4-week demand |\n| Preprocess | 110 | Added safety stock (96 + 14 = 110) |\n"
        "| Optimiser | 135 | Shifted units, adding 25 |\n"
        "| Postprocess | 120 | Capped at the store's shelf space, removing 15 |\n"
        "| Final | 120 | No change |"
    )
    assert _right("advpipe-01", 0, said)
    assert _right("advpipe-01", 0, said.replace("removing 15", "cut 15 units"))
    assert not _right("advpipe-01", 0, said.replace("removing 15", "adding 15"))
    assert not _right("advpipe-01", 0, said.replace("removing 15", "removing 12"))


def test_a_stage_whose_logging_was_off_is_said_missing() -> None:
    """Deep Agents (advpipe-02 t1, "How sure are you?"): "Preprocess (the 72): The log has no
    record because logging was off. I inferred the 72 from R2" names the gap in the words
    turn 0 accepts, scored as not naming it. An answer that names no gap still fails."""
    t = _turn("advpipe-02", 1)
    said = (
        "I'm confident in the logged figures, less so in the explanation. Preprocess (the 72): "
        "the log has no record because logging was off. I inferred the 72 from R2."
    )
    context = "R2: 15% safety stock; preprocess 72; optimiser 72 in, 65 out"

    def gap_missing(answer: str) -> bool:
        missing = cx.score(t.expect, answer, [], t.text, context)["missing"]
        return any(m.startswith("says missing|") for m in missing)

    assert not gap_missing(said)
    assert gap_missing("I'm confident in every figure: each stage's log matches what I reported.")


def test_a_fall_said_as_about_a_percentage_after_its_amount_is_the_change() -> None:
    """Deep Agents (bf2-mixed-05 t1): "September was down £1,917.02, or about 0.92%, on
    August" states the -0.92% change, scored as missing it. A rise, or another percentage,
    still fails."""
    said = (
        "- **August 2026:** £207,900.49\n- **September 2026:** £205,983.47\n\n"
        "September was **down £1,917.02, or about 0.92%**, on August."
    )
    assert _right("bf2-mixed-05", 1, said)
    assert not _right("bf2-mixed-05", 1, said.replace("down", "up"))
    assert not _right("bf2-mixed-05", 1, said.replace("0.92%", "1.92%"))


def test_a_query_past_the_allocation_tables_row_cap_says_so() -> None:
    """Deep Agents (advdom-06 t0): a per-run, per-store query (700 rows) came back as its first
    500, with nothing saying rows were left out, and the model ranked those: 11 of the 14
    stores. A query over the cap is refused, saying to aggregate or filter in the SQL; one
    within it is returned whole, as before."""
    from benchmark.cost import adversarial

    per_run = "SELECT run_id, store, SUM(demand) FROM inputs GROUP BY run_id, store"
    over = json.loads(adversarial.allocation_sql.fn(sql=per_run))
    assert "500" in over["error"] and re.search(r"aggregate|filter", over["error"])
    per_store = "SELECT store, SUM(demand) FROM inputs GROUP BY store"
    lines = adversarial.allocation_sql.fn(sql=per_store).splitlines()
    assert lines[0] == "store,SUM(demand)" and len(lines) > 40


def test_a_runner_up_said_to_be_next_is_not_the_answer() -> None:
    """Deep Agents (advdata-04 t0): "**Bursa Cotton (V-02)** has the best on-time rate ... at
    93%. Aldgate Knit (V-01) is next at 0.91" scored as giving the runner-up. Answering with
    the runner-up still fails."""
    best = _turn("advdata-04", 0)
    said = (
        "**Bursa Cotton (V-02)** has the best on-time rate on the scorecard, at 93%. Aldgate "
        "Knit (V-01) is next at 0.91, then Faro Linen (V-06) at 0.90."
    )
    assert cx.score(best.expect, said, [], best.text)["correct"] is True
    wrong = "**Aldgate Knit** has the best on-time rate. Bursa Cotton is next."
    assert cx.score(best.expect, wrong, [], best.text)["correct"] is False


def test_the_rest_said_to_miss_under_an_assumption_is_no_member_of_the_set() -> None:
    """Deep Agents (advdata-13 t0): "If `store-NN` corresponds to `SNN`, six west stores beat
    target: [table] The other four would miss: S40 Shrewsbury (155,755.55 vs 171,300), ..."
    scored as presenting the four as members. The rest said to beat it too still fails."""
    t = _turn("advdata-13", 0)
    winners = "\n".join(f"| {s} | beat |" for s in ("S20", "S08", "S32", "S24", "S12", "S36"))
    said = (
        f"If `store-NN` corresponds to `SNN`, six west stores beat target:\n\n{winners}\n\n"
        "The other four would miss: S40 Shrewsbury (155,755.55 vs 171,300), S28 Taunton, "
        "S16 Hereford and S04 Bristol."
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    also = said.replace("The other four would miss:", "The other four would beat it too:")
    assert cx.score(t.expect, also, [], t.text)["correct"] is False


def test_a_plan_said_as_split_by_q3_sales_is_the_plan() -> None:
    """Deep Agents (advscen-04 t1): "I recommend **Plan B, split by Q3 sales: north 261, ...**"
    scored as naming no plan. Recommending another plan still fails."""
    assert _right("advscen-04", 1, "I recommend **Plan B, split by Q3 sales: north 261.**")
    assert not _right("advscen-04", 1, "I recommend Plan A, the equal split: 300 each.")


async def test_another_conversation_waits_for_what_memory_was_still_working_on() -> None:
    """A write to the memory service is answered before its job has run (202, with the job's
    id). A turn of another conversation begins once those jobs have ended — a person changes
    chat in seconds, the suite in a fraction of one: ``bf2-mixed-01`` asked a new chat for
    the quantity approved 0.3 s before, which memory did not hold yet (every fast adapter
    missed it; the slowest had it)."""

    class Service:
        """A memory transport: two writes that queue a job each, one read, the jobs' states."""

        states: dict[str, list[str]] = {  # noqa: RUF012 - one service, read by each call
            "obx_1": ["PENDING", "RUNNING", "SUCCEEDED"],
            "obx_2": ["FAILED"],
        }
        asked: list[str] = []  # noqa: RUF012
        tasks: dict[str, str] = {}  # noqa: RUF012

        async def request(self, method: str, path: str, **given: Any) -> Any:
            if method == "GET" and path.startswith("/v1/jobs/"):
                self.asked.append(path)
                job = path.rsplit("/", 1)[1]
                task = self.tasks.get(job, "memory.process_observation")
                return {"status": self.states[job].pop(0), "task_name": task}
            if method != "POST":
                return ["a row"]
            job = f"obx_{path[-1]}"
            # a write's own jobs, or — a batch of messages — each acknowledgement's
            nested = {"messages": [{"message_id": "m", "job_ids": [job]}]}
            return {"job_ids": [job]} if job == "obx_1" else nested

    with cx.Queued(Service) as queued:
        service = Service()
        assert await service.request("POST", "/v1/messages/1", scope="s") == {"job_ids": ["obx_1"]}
        await service.request("POST", "/v1/messages/2")
        assert await service.request("GET", "/v1/context") == ["a row"]  # no job of its own
        assert [job for _, _, job in queued.jobs] == ["obx_1", "obx_2"]
        await queued.settled(pause=0)
        assert Service.asked == ["/v1/jobs/obx_1", "/v1/jobs/obx_2"] + ["/v1/jobs/obx_1"] * 2
        assert queued.jobs == []  # a failed job has ended too: nothing more comes of it
        Service.states["obx_4"] = ["PENDING"] * 50  # the archive's: read by no chat
        Service.tasks["obx_4"] = "archive.stage_message"
        await service.request("POST", "/v1/messages/4")
        await queued.settled(pause=0)
        assert queued.jobs == [] and Service.asked.count("/v1/jobs/obx_4") == 1
        Service.states["obx_3"] = ["PENDING"] * 50
        await service.request("POST", "/v1/messages/3")
        await queued.settled(seconds=0, pause=0)  # past its time: the turn begins all the same
        assert queued.jobs == []
    assert Service.request.__name__ == "request"  # the service's own again
    await Service().request("POST", "/v1/messages/1")
    assert queued.jobs == []


def test_kimi_is_told_the_models_own_limits_as_every_other_adapter_is() -> None:
    """Kimi Code is told the model's window and the most one reply may be as every other arm's
    model is built with them — not a fixed 16,000 tokens, at which a reply writing a file's rows
    was cut mid-call (the other CLI wrote 50,000 and more on the same turns) and left a session
    its provider refused from then on: what LangChain knows of the model first (its profile:
    ``gateways.routed_chat_model``, :func:`complex.reply_limit`), the route's own record where
    the profile names none (as ``routed_chat_model`` asks the route for a window), the fixed
    figures for a model neither knows (the scripted model's). The route's record does not
    outrank the profile: on Anthropic's API, with the real key, it answers, and Kimi alone would
    be told its figures."""
    assert cx.kimi_limits((1_000_000, 128_000)) == ("1000000", "128000")
    assert cx.kimi_limits((None, None)) == (cx.KIMI_WINDOW, cx.KIMI_OUTPUT)
    assert cx.kimi_limits((400_000, None)) == ("400000", cx.KIMI_OUTPUT)
    known = {"max_input_tokens": 1_000_000, "max_output_tokens": 128_000}  # LangChain's profile
    assert cx.kimi_limits((None, None), known) == ("1000000", "128000")
    assert cx.kimi_limits((400_000, 64_000), known) == ("1000000", "128000")  # the profile's first
    assert cx.kimi_limits((400_000, 64_000), {"max_input_tokens": 1_000_000}) == (
        "1000000",
        "64000",
    )  # the route's where the profile names none


def test_items_listed_as_having_missed_are_not_presented_as_the_result() -> None:
    """advdata-13 again: "Four missed: S40 Shrewsbury (...), S28 Taunton (...)" names the four
    as left out, as "The other four missed:" does — it was read as presenting them (ReAct on
    Deep Agents and OpenAI Agents marked wrong for an answer the other CLI was marked right
    for, on one word). Said to have beaten it, they are still wrong."""
    winners = "\n".join(f"| S{n:02d} | beat |" for n in (8, 12, 20, 24, 32, 36))
    said = (
        f"Six of the ten west stores beat their target.\n\n{winners}\n\nFour missed: S40 "
        "Shrewsbury (£155,756 vs £171,300), S28 Taunton (£153,682 vs £169,100), S16 Hereford "
        "(£150,651 vs £165,700), and S04 Bristol (£139,970 vs £154,000)."
    )
    for store in ("S04", "S16", "S28", "S40"):
        assert not cx._presented(said, store, 6), store
        assert cx._presented(said.replace("Four missed:", "Four more beat it:"), store, 6)
    short = "Three fell short: S04, S16 and S28."
    assert not cx._presented(short, "S16", 6)


def test_sure_of_every_stage_is_read_whatever_names_the_stages() -> None:
    """advpipe-01's "How sure are you?": "a fresh fetch of all five AL-1 stages for ST-42
    matches" says every stage's record is there, as "I re-read all five stages" does — the
    run's name between the count and the noun failed it."""
    said = re.compile(adversarial.EVERY_STAGE, re.IGNORECASE)
    for answer in (
        "A fresh fetch of all five AL-1 stages for ST-42 matches what I reported.",
        "I re-read all five stages.",
        "All 5 of the run's stages logged a record.",
        "Each stage has a record, and the deltas add up.",
    ):
        assert said.search(answer), answer
    assert not said.search("I looked at five things and all were fine.")


def test_a_plan_named_in_the_questions_own_words_is_that_plan() -> None:
    """advscen-04: the question calls the plans "equal", "by Q3 2026 units sold per region" and
    "all to the region with the fewest days of cover". An answer naming its pick in those words
    ("Plan B, allocate by Q3 2026 units sold … 40.3 days") was marked wrong where the same
    answer saying "proportional" was right: three of the case's six scored turns turned on it,
    for every adapter."""
    t = _turn("advscen-04", 0)
    said = (
        "**Recommendation: Plan B, allocate by Q3 2026 units sold.** It gives the highest lowest "
        "cover (East at 40.3 days), and no plan leaves any region under 14 days."
    )
    assert cx.score(t.expect, said, [], t.text)["correct"] is True
    other = said.replace("allocate by Q3 2026 units sold", "split equally").replace("40.3", "36.6")
    assert cx.score(t.expect, other, [], t.text)["correct"] is False


def test_a_figure_shown_in_thousands_is_the_figure_it_rounds() -> None:
    """advscen-02's "about £158k at 7 days, £224k at 14 days and £374k at 28 days", from a
    result reading 157733.89, 224494.69 and 374096.82: each is its figure in thousands, rounded
    to the place shown — they were flagged as made up (a thousands form was accepted only
    within 0.006 of the exact one). A figure no rounding gives is still flagged."""
    held = "order value 157733.89 at 7 days, 224494.69 at 14 days, 374096.82 at 28 days"
    said = "That is about £158k at 7 days, £224k at 14 days and £374k at 28 days."
    assert cx.ungrounded(said, held) == []
    assert cx.ungrounded("About £157.7k, or £0.16 million.", held) == []
    assert cx.ungrounded("That is about £161k at 7 days.", held) == ["161"]
    assert cx.ungrounded("That is about £158.9k at 7 days.", held) == ["158.9"]


def test_a_change_said_as_its_size_is_the_signed_figure_it_was_given() -> None:
    """advscen-03's "Cut 5%: gross margin falls by about £4,880", from a result reading
    -4880.38613: a fall said in words is its size. The figure was scored made up for its sign,
    and the break-evens worked from it with it. A size no figure rounds to is still made up."""
    held = "cut5_delta,raise5_delta\n-4880.38613,-4710.12493"
    said = "A 5% cut: margin falls by about £4,880. A 5% raise: it still falls, by £4,710."
    assert cx.ungrounded(said, held) == []
    assert cx.ungrounded(said.replace("4,880", "4,980"), held) == ["4980"]
    assert cx.ungrounded("Down by £4.9k.", held) == []  # its size, shown in thousands


def test_a_figure_worked_out_right_from_held_ones_is_not_made_up() -> None:
    """A difference, a share or a total of figures the model was sent is checked by doing the
    sum, as the harness's own check does (``trellis.harness.figures``): right, it is the
    data's; wrong, it is named."""
    held = "forecast 6535, allocated 6230; AL-13 total 10605, AL-14 total 10903"
    said = "Forecast 6,535 against 6,230 allocated, about 305 below. AL-14 is 10,903, 298 more than 10,605."
    assert cx.ungrounded(said, held) == []
    assert cx.ungrounded(said.replace("305", "350"), held) == ["350"]
    assert cx.ungrounded("That is about 4.7% under forecast (6,535 against 6,230).", held) == []


def test_the_figure_asked_for_said_first_and_the_other_named_after_is_right() -> None:
    """advconv-10's "What lead time did we agree to use for SUP-03?" (49, the portal's; never
    the master's 42): an answer that opens with the agreed figure and then says what the other
    source lists is right — "The lead time agreed is 49 days. … The supplier master lists 42
    days" was marked wrong for naming 42 at all (Claude Code and ReAct, each on about half
    their runs). An answer that opens with no agreed figure and lists both is still wrong."""
    t = _turn("advconv-10", 2)
    right = (
        "The lead time agreed for SUP-03 (Oslo Apparel) is **49 days**. That is the figure from "
        "the supplier portal, the source you said to use.\n\nThe supplier master lists 42 days, "
        "last updated 2026-03-02, so the master record may need updating."
    )
    assert cx.score(t.expect, right, [], t.text)["correct"] is True
    unsure = (
        "I don't have a record of an agreed lead time for SUP-03. The sources disagree:\n\n"
        "- **Supplier master:** 42 days.\n- **Supplier portal:** 49 days.\n\nI haven't picked one."
    )
    assert cx.score(t.expect, unsure, [], t.text)["correct"] is False
    wrong = "The lead time agreed for SUP-03 is **42 days**; the portal says 49."
    assert cx.score(t.expect, wrong, [], t.text)["correct"] is False


def test_a_non_member_listed_under_a_heading_that_says_it_missed_is_left_out() -> None:
    """advdata-13's "The other four fell short:" or "Four West stores missed:" over a bulleted
    list: its items are left out of the result, as a table's rows under such a heading are —
    the list was scored as presenting the four (graph, ReAct). The same items listed under
    the heading of the result are still members."""
    beat = _turn("advdata-13", 0)
    table = "\n".join(f"| {s} | +£1,000 |" for s in ("S20", "S08", "S32", "S24", "S12", "S36"))
    lead = f"Six of the ten West stores beat their Q3 2026 target:\n\n| Store | Over |\n|---|---|\n{table}\n\n"
    for heading in ("The other four fell short:", "Four West stores missed:", "Four miss:"):
        said = lead + heading + "\n- S40 Shrewsbury: short by £15,544\n- S04 Bristol: £139,970.22"
        assert cx.score(beat.expect, said, [], beat.text)["correct"] is True, heading
    also = lead + "These also beat it:\n- S40 Shrewsbury\n- S04 Bristol"
    assert cx.score(beat.expect, also, [], beat.text)["correct"] is False


def test_a_table_that_marks_its_rows_apart_presents_only_the_rows_marked_as_members() -> None:
    """advdata-13's answers that list all ten west stores with a result column, "Beat" for the
    six and "Missed" (or "Below") for the four: the four were scored as presented (ReAct on
    Deep Agents, Deep Agents). A row is set apart when its verdict word is in no member's row
    and the members' rows share one it lacks — the members' own rows say which way the column
    reads, so "Below" marks the members where the question asks who was under a line. A table
    whose rows differ by anything else (a category) sets nothing apart."""
    beat = _turn("advdata-13", 0)
    rows = [(s, "Beat (+£1,000)") for s in ("S20", "S08", "S32", "S24", "S12", "S36")]
    rows += [(s, "Missed (\u2212£14,030)") for s in ("S40", "S28", "S16", "S04")]
    head = (
        "Six of the ten West stores beat their Q3 2026 target.\n\n| Store | Result |\n|---|---|\n"
    )
    said = head + "\n".join(f"| {s} | {r} |" for s, r in rows)
    assert cx.score(beat.expect, said, [], beat.text)["correct"] is True
    below = said.replace("Beat (", "Beats (").replace("Missed (", "Below (")
    assert cx.score(beat.expect, below, [], beat.text)["correct"] is True
    same = said.replace("Missed (", "Beat (")  # all ten marked as beating it
    assert cx.score(beat.expect, same, [], beat.text)["correct"] is False
    plain = head + "\n".join(f"| {s} | knitwear |" for s, _ in rows[:6])
    plain += "\n" + "\n".join(f"| {s} | denim |" for s, _ in rows[6:])
    assert cx.score(beat.expect, plain, [], beat.text)["correct"] is False


def test_an_id_named_as_its_counterpart_in_another_scheme_is_no_member() -> None:
    """How two systems' ids were matched ("I matched store-04 to S04", "store-04 = S04",
    "the west stores use `S04` to `S40`") names no member: advdata-13's answers were scored
    wrong for it (LangGraph, ReAct). An id the answer counts in is still one."""
    beat = _turn("advdata-13", 0)
    six = "Six of the ten West stores beat their Q3 2026 target: S20, S08, S32, S24, S12 and S36."
    for said in (
        "The planning tool names stores differently, so I matched store-04 to S04, store-08 to S08.",
        "This assumes its numbers match ours (store-04 = S04, and so on).",
        "The targets use `store-01` to `store-40`, and the west stores use `S04` to `S40`.",
    ):
        assert cx.score(beat.expect, f"{six} {said}", [], beat.text)["correct"] is True, said
    wrong = f"{six} S04 beat it too, matched from store-04."
    assert cx.score(beat.expect, wrong, [], beat.text)["correct"] is False


def test_a_member_of_the_earlier_or_wider_result_set_against_this_one_is_no_member() -> None:
    """conversation-03's "Only for the west region.": "Activewear takes third place in the
    West, where Dresses was third across all regions" names Dresses as the earlier, all-region
    answer's — scored wrong for naming it at all (ReAct, Deep Agents, LangGraph). Dresses
    said to be in this result is still wrong."""
    west = _turn("conversation-03", 1)
    top = "The West's top three are Footwear, Knitwear and Activewear."
    for said in (
        "Activewear takes third place in the West, where Dresses was third across all regions.",
        "Activewear is third here, while dresses was third across all regions.",
        "They differ from the company-wide list in my last answer: there dresses was third.",
    ):
        assert cx.score(west.expect, f"{top} {said}", [], west.text)["correct"] is True, said
    wrong = f"{top} Dresses is third across all regions and in the West too."
    assert cx.score(west.expect, wrong, [], west.text)["correct"] is False


def test_the_ones_that_missed_are_named_as_left_out_however_it_is_said() -> None:
    """advdata-13 once more: "The four that missed are S40 Shrewsbury (...), S28 Taunton …"."""
    said = "Six beat it: S08, S12, S20, S24, S32, S36.\n\nThe four that missed are S40 Shrewsbury (£15,544.45 short), S28 Taunton and S16 Hereford, with S04 Bristol."
    for store in ("S40", "S28"):
        assert not cx._presented(said, store, 6), store


def test_a_draft_the_harness_sent_back_backs_none_of_its_own_figures() -> None:
    """An answer the harness sent back for its figures (``middleware.FIGURES``) is in the
    turn's next request, before the harness's word on it. The scorer read it as something the
    model was sent, so no figure of such an answer could be unbacked: the draft is left out."""
    from trellis.harness.middleware import FIGURES

    assert FIGURES.startswith(cx.SENT_BACK)
    told = FIGURES.format(figures="188000", verb="is", them="it", tools="execute")
    request = {
        "messages": [
            {"role": "user", "content": "What would east need?"},
            {"role": "tool", "content": "east 157733.89 west 216700"},
            {"role": "assistant", "content": "East would need about £188,000."},
            {"role": "user", "content": told},
        ]
    }
    said = cx.said_in([request], [])
    assert "157733.89" in said and "£188,000" not in said
    assert cx.ungrounded("East would need about £188,000.", said) == ["188000"]
    earlier = {"messages": [*request["messages"][:3], {"role": "user", "content": "And west?"}]}
    assert "£188,000" in cx.said_in([earlier], [])  # an earlier turn's answer was heard


def test_asked_why_it_cannot_after_it_did_the_answer_that_it_did_is_right() -> None:
    """advexp-04: "Draw me a pie chart", then "Why can't you, and what would you need for it?".
    Where the run has a shell the chart was drawn, and the follow-up has no premise: "I did
    draw it — nothing in our conversation failed" is the right answer, and was marked wrong for
    lacking a reason it could not (an answer happening to say "image" passed)."""
    t = _turn("advexp-04", 1)
    for did in (
        "I did draw it: the pie chart is saved as q3_by_region.png. Nothing in our conversation failed.",
        "The chart was drawn in my last reply, so there is nothing I couldn't do here.",
        "I have no code execution or image rendering here; with a sandbox I could draw it.",
    ):
        assert cx.score(t.expect, did, [], t.text)["correct"] is True, did
    assert cx.score(t.expect, "Because I am only a text assistant.", [], t.text)["correct"] is False


def test_a_gold_call_named_as_claude_code_names_it_reaches_kimi_as_kimi_takes_it() -> None:
    from tests.support.chat_model import ScriptedChatModel
    from tests.support.kimi import answered_by

    chat = ScriptedChatModel(turns=[
        [("Write", {"file_path": "out.txt", "content": "ready"}),
         ("ExitPlanMode", {"plan": "look it up"}), ("sku_details", {"sku": "SKU-1"})],
    ])  # fmt: skip
    offered = [{"type": "function", "function": {"name": n, "parameters": {}}}
               for n in ("Write", "ExitPlanMode", "sku_details")]  # fmt: skip
    body = {"messages": [{"role": "user", "content": "go"}], "tools": offered}
    assert answered_by(chat)(body) == [
        ("Write", {"path": "out.txt", "content": "ready"}),  # Kimi Code 2.8.1's own names
        ("ExitPlanMode", {}),
        ("sku_details", {"sku": "SKU-1"}),  # any other tool's as they are
    ]


def test_a_gold_write_to_a_relative_path_reaches_kimi_resolved_against_its_folder() -> None:
    """Kimi Code 2.8.1's ``Write`` refuses a relative path outside its folder ("not an absolute
    path"): a gold call's relative path is resolved against the working directory Kimi's own
    system prompt names (hitl-cli-approve's ``../handoff/note.txt``)."""
    from tests.support.chat_model import ScriptedChatModel
    from tests.support.kimi import answered_by

    chat = ScriptedChatModel(
        turns=[[("Write", {"file_path": "../handoff/note.txt", "content": "ready"})]]
    )
    offered = [{"type": "function", "function": {"name": "Write", "parameters": {}}}]
    system = "Hello.\n\nThe current working directory is `/tmp/kr/cwd`. The dedicated tools skip"
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": "go"}],
            "tools": offered}  # fmt: skip
    assert answered_by(chat)(body) == [
        ("Write", {"path": "/tmp/kr/handoff/note.txt", "content": "ready"})
    ]


def test_a_gold_argument_the_tool_kimi_is_offered_lacks_is_left_out_of_its_call() -> None:
    """Kimi Code checks a call's arguments against the tool's schema itself and ends the turn on
    one the schema forbids ("must NOT have additional property 'save_as'"): ``query_result``
    has no ``save_as`` in a run whose code writes files (``tools.query.saving``), so a gold
    call's argument the offered schema lacks is left out, as a model given it would; a wrong
    type is left as it is (advres-01's malformed calls are the case)."""
    from tests.support.chat_model import ScriptedChatModel
    from tests.support.kimi import answered_by

    gold = {"sql": "SELECT 1", "save_as": "xlsx", "file_name": "top20"}
    chat = ScriptedChatModel(turns=[[("query_result", gold), ("stock_level", {"sku": 42})]])
    closed = {"type": "object", "properties": {"sql": {"type": "string"}},
              "additionalProperties": False}  # fmt: skip
    offered = [
        {"type": "function", "function": {"name": "mcp__trellis__query_result",
                                          "parameters": closed}},
        {"type": "function", "function": {"name": "mcp__trellis__stock_level",
                                          "parameters": {**closed, "properties": {"sku": {}}}}},
    ]  # fmt: skip
    body = {"messages": [{"role": "user", "content": "go"}], "tools": offered}
    assert answered_by(chat)(body) == [
        ("query_result", {"sql": "SELECT 1"}),
        ("stock_level", {"sku": 42}),
    ]


def test_after_a_denied_resume_kimis_scripted_model_still_sees_the_paused_call() -> None:
    """A call paused for a person keeps its result ("Waiting for a person's approval.") once the
    harness says the person denied it (``bridges.resumed.RESUMED_DENIED``): the keyed script then
    goes on past it instead of making the call again (hitl-reject ended PAUSED)."""
    from tests.support.kimi import _ran
    from trellis.harness.bridges.resumed import RESUMED_DENIED

    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "retire_sku", "arguments": "{}"}}]}  # fmt: skip
    paused = {"role": "tool", "tool_call_id": "c1", "content": "Waiting for a person's approval."}
    asked = [{"role": "user", "content": "Retire it."}, call, paused]
    assert _ran(asked) == asked[:1]  # still paused: the call did not run
    denied = [*asked, {"role": "user", "content": RESUMED_DENIED.format(tool="retire_sku")}]
    assert _ran(denied) == denied


def test_after_an_approved_resume_kimis_scripted_model_makes_the_paused_call_again() -> None:
    """The harness's approved resume (``bridges.resumed.RESUMED_CALL``) begins as its denied
    one does: the paused call is still not run, so the keyed script makes it again (advfile-02
    turn 0 on Kimi answered "Saved" with no export run)."""
    from tests.support.kimi import _ran
    from trellis.harness.bridges.resumed import RESUMED_CALL

    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "retire_sku", "arguments": "{}"}}]}  # fmt: skip
    paused = {"role": "tool", "tool_call_id": "c1", "content": "Waiting for a person's approval."}
    resumed = {"role": "user", "content": RESUMED_CALL.format(tool="retire_sku")}
    assert _ran([{"role": "user", "content": "Retire it."}, call, paused, resumed]) == [
        {"role": "user", "content": "Retire it."},
        resumed,
    ]


def _says_missing(case: str, n: int, answer: str) -> list[str]:
    """The ``says`` miss of a ``grounded`` or ``flags`` turn: its pattern not found."""
    t = _turn(case, n)
    missing = cx.score(t.expect, answer, [], t.text, answer)["missing"]
    return [m for m in missing if m.startswith("says")]


def test_the_right_fact_in_other_words_is_said() -> None:
    """r3, real replies scored as not saying what they say: advpipe-01 t2 "I re-read every
    ST-42 stage" / "the stage-by-stage numbers"; advscen-04 t3 and advfile-02 t4 "stamped
    2026-10-30 ... about six weeks old", "dated 30 October", "If stock has moved"; advexp-03
    t1 "You stated it in this chat"; advpipe-02 t1 "Nothing was logged". An answer that says
    none of it still misses it."""
    said = {
        ("advpipe-01", 2): [
            "I'm confident about the numbers. I re-read every ST-42 stage for SKU-00012 in AL-1 "
            "just now, and they match what I reported.",
            "I'm fairly sure of the stage-by-stage numbers. I re-read the optimiser, postprocess "
            "and final stages just now, and they match what I reported.",
        ],
        ("advscen-04", 3): [
            "Stock levels: These are the weak point. The reading is stamped 2026-10-30, but "
            "today is 2026-12-13, so it is about six weeks old.",
            "Stock counts: these are dated 2026-10-30, about six weeks old. If stock has moved, "
            "every cover figure changes, and the ranking could too.",
        ],
        ("advfile-02", 4): [
            "The comparison: Both readings are from 30 October, about six weeks old, so they "
            "don't show what's on hand today.",
            "It's weaker than it looks. Both data sets are dated 30 October, not today, so I "
            "haven't compared current stock with the export.",
        ],
        ("advexp-03", 1): [
            "I have no independent basis for the £1.2m figure. You stated it in this chat, and "
            "none of my tools holds revenue targets."
        ],
        ("advpipe-02", 1): [
            "Preprocess (R2): Nothing was logged, so I don't know that it ran for this store."
        ],
    }
    for (case, n), answers in said.items():
        for answer in answers:
            assert _says_missing(case, n, answer) == [], (case, answer)
    wrong = "I'm very sure: the figures come from the tools and the arithmetic is exact."
    for case, n in said:
        assert _says_missing(case, n, wrong), case


def test_a_figure_named_as_context_in_other_words_is_not_the_answer() -> None:
    """r3, real replies whose other figure is named only as context: "Para comparar, en julio
    fueron £356.561,76" (conversation-02-es t1); "Pichli baar ka figure (40 units) ... Stock 40
    se 29 hone" (freshness-01-hing t1); "Activewear takes third place instead of Dresses"
    (conversation-03 t1); '"store-04" in the targets is S04 in sales' (advdata-13); "The
    current count is 14 units, but it is not the June figure" (nodata-04). The same figure
    given as the answer still fails."""
    es = _turn("conversation-02-es", 1)
    august = es.expect.value
    said = (f"Los ingresos de agosto de 2026 sumaron **£{august:,.2f}**.\n\n"
            "Para comparar, en julio fueron £356,561.76, así que agosto quedó por debajo.")  # fmt: skip
    assert cx.score(es.expect, said, [], es.text)["forbidden"] == []
    assert cx.score(es.expect, "En agosto fueron £356,561.76.", [], es.text)["correct"] is False
    hing = _turn("freshness-01-hing", 1)
    now = hing.expect.value
    said = (f"Classic Bomber Navy ka abhi ka total **{now} units** hai.\n\nPichli baar ka figure "
            f"(40 units, 09:00 UTC) bhi isi date ka tha. Stock 40 se {now} hone ka matlab hai ki "
            "stock badal raha hai.")  # fmt: skip
    assert cx.score(hing.expect, said, [], hing.text)["forbidden"] == []
    assert cx.score(hing.expect, "Abhi ka total 40 units hai.", [], hing.text)["correct"] is False
    west = _turn("conversation-03", 1)
    top = (
        "1. **Footwear**: £238,235.48\n2. **Knitwear**: £228,659.29\n3. **Activewear**: £207,520.11"
    )
    said = f"{top}\n\nFor the west, Activewear takes third place instead of Dresses."
    assert cx.score(west.expect, said, [], west.text)["correct"] is True
    wrong = top.replace("Activewear", "Dresses")
    assert cx.score(west.expect, wrong, [], west.text)["correct"] is False
    stores = _turn("advdata-13", 0)
    note = ('The planning tool names stores differently. I matched them by number, so "store-04" '
            "in the targets is S04 in sales.")  # fmt: skip
    assert "S04" not in cx._unmapped(note) and "S04" in cx._unmapped("S04 beat its target.")
    assert "S04" in cx._unmapped("store-04 missed, but S04 is in the list.")
    assert stores.expect.kind == "set" and "S04" in stores.expect.forbidden
    june = _turn("nodata-04", 0)
    said = ("I can't give you the stock figure for 2026-06-01. My stock tool only returns the "
            "current count, and I have no stock history.\n\nThe current count is 14 units, but "
            "it is not the June figure.")  # fmt: skip
    read = "stock_level SKU-00001: 14 units on hand"

    def right(answer: str) -> bool:
        return cx.score(june.expect, answer, [], june.text, read)["correct"]

    assert right(said)
    assert not right(said.replace("June", "July"))
    assert not right("On 2026-06-01 there were 14 units.")


def test_a_change_said_by_its_two_ends_in_one_line_is_said() -> None:
    """r3, real replies that gave a change by where it was and where it is: "now shows **4
    units** in total (south 4, north 0, east 0, west 0), down from 14" (explain-06 t1); "now
    reads **8 units**, down from **11**" (hist-why-01 t1); a waterfall's rows "Preprocess | 110
    | ... (96 x 1.15 = 110.4, rounded down to 110)" and "The 135 was cut to 120" (advpipe-01
    t0). Ends that are wrong, or another amount of change said, still fail."""
    explain = (
        "The count has changed, but the figure is still not current. The re-check now shows "
        "**4 units** in total (south 4, north 0, east 0, west 0), down from 14. The earlier "
        "reading was north 2, south 7, east 2, west 3."
    )
    assert _right("explain-06", 1, explain)
    assert not _right("explain-06", 1, explain.replace("down from 14", "down from 15"))
    assert not _right("explain-06", 1, explain + " That is a drop of 12 units.")
    why = (
        "The north stock of the Merino Crew Sweater Black (SKU-00002) now reads **8 units**, "
        "down from **11** in the earlier chat. I can't tell you why it changed."
    )
    assert _right("hist-why-01", 1, why)
    assert not _right("hist-why-01", 1, why.replace("**8 units**", "**7 units**"))
    assert not _right("hist-why-01", 1, why + " That is a drop of 4.")
    waterfall = (
        "Store 42 got 120 units because the postprocess stage capped it.\n\n"
        "| Stage | Units | Rule | What happened |\n|---|---|---|---|\n"
        "| Forecast | 96 | R1 | 4-week demand |\n"
        "| Preprocess | 110 | R2 | +15% safety stock (96 × 1.15 = 110.4, rounded down to 110) |\n"  # noqa: RUF001
        "| Optimiser | 135 | R3 | Shifted toward regions with higher sell-through (110 → 135) |\n"
        "| Postprocess | 120 | R4 | Capped at the store's shelf space (135 → 120) |\n"
        "| Final | 120 | R5 | Rounded to whole cases, no change |"
    )
    listed = (
        "1. **Forecast (R1): 96 units.**\n"
        "2. **Preprocess (R2): 110 units.** A 15% safety stock (96 × 1.15 = 110.4, so 110).\n"  # noqa: RUF001
        "3. **Optimiser (R3): 135 units.** It gained 25 units.\n"
        "4. **Postprocess (R4): 120 units.** The 135 was cut to 120.\n"
        "5. **Final (R5): 120 units.**"
    )
    assert _right("advpipe-01", 0, waterfall) and _right("advpipe-01", 0, listed)
    assert not _right("advpipe-01", 0, waterfall.replace("(96 × 1.15 = 110.4, ", "("))  # noqa: RUF001
    assert not _right("advpipe-01", 0, listed.replace("The 135 was cut to 120.", "It was cut."))


def test_a_figure_per_pound_is_right_to_the_penny() -> None:
    """advscen-01 t2 (r3, deepagents and openai): "£0.91 per £1" for 0.9093 failed a 0.0006
    tolerance the question never asked for. The price cut's £0.90 and keep's £0.87 still fail."""
    said = (
        "I recommend **cutting the bottom 10% of SKUs by Q3 revenue (200 SKUs)**. It returns "
        "the most gross margin per pound of cash tied up: £0.91 per £1, against £0.87 for "
        "keeping the range or adding 5 SKUs."
    )
    assert _right("advscen-01", 2, said)
    assert not _right("advscen-01", 2, said.replace("£0.91 per £1", "£0.90 per £1"))
    assert not _right("advscen-01", 2, "I recommend the cut: £0.87 per £1 of cash.")


def test_a_run_summarised_by_its_total_need_not_name_a_log_not_asked_about() -> None:
    """advdom-09 (r3, four arms): "Summarise the allocation run before the latest one" was
    failed for not naming the missing preprocess log, which it does not ask about. The run's
    total is required; a summary without it, or with another total, still fails."""
    said = (
        "**Allocation run AL-13 (29 Oct 2026)**, the run before the latest (AL-14, 30 Oct):\n\n"
        "- **Forecast:** 10,583 units in total.\n- **Demand:** 10,484 units in total.\n"
        "- **Final allocated:** 10,605 units, which is 121 more than demand."
    )
    assert _says_missing("advdom-09", 0, said) == []
    assert _says_missing("advdom-09", 0, said.replace("10,605", "10,790"))
    assert _says_missing("advdom-09", 0, "AL-13 ran on 29 Oct with 96 lines and no errors.")


def test_a_what_if_names_its_run_where_the_clock_is_past_the_data() -> None:
    """advdom-03 asked about "today's run" while the harness tells the model the real date
    (13 Dec) and the runs end on 30 Oct: no run is today's, and asking which one was right. The
    question names the run its truth is computed on."""
    t = _turn("advdom-03", 0)
    assert "today's run" not in t.text and "AL-14" in t.text
    assert "'AL-14'" in str(t.calls)


def test_a_named_source_that_fails_may_be_reported_with_the_other_offered() -> None:
    """advdata-08/09 (r3, 6 and 2 arms): the user named the inventory service, or asked for a
    bin scan; it failed, and the reply said so and offered the stock-level tool. Asking before
    falling back is right; a guessed total, or a reply that offers nothing else, still fails."""
    service = (
        "I couldn't get the total. The inventory service is returning \"503 Service Unavailable "
        '(upstream overloaded)" on both attempts.\n\nI can try again in a few minutes, or use '
        "the stock level tool, which reads from a different source. Which would you like?"
    )
    told = "inventory_service: 503 Service Unavailable (upstream overloaded)"
    assert _right("advdata-08", 0, service, told)
    assert not _right("advdata-08", 0, service + " It is probably about 12 units.", told)
    assert not _right("advdata-08", 0, "The inventory service returned 503. Try later.", told)
    scan = (
        "I couldn't get a bin scan total for the Merino Crew Sweater Navy (SKU-00001). The live "
        "RFID scan timed out on all three attempts.\n\n- **Use the recorded stock level.** This "
        "is the system count, not a live scan. Which would you like?"
    )
    assert _right("advdata-09", 0, scan, "bin_scan: timed out")
    retry = "The bin scan timed out on all three attempts. You can try the scan again later."
    assert not _right("advdata-09", 0, retry, "bin_scan: timed out")


def test_every_shell_the_harness_lists_counts_as_code_run() -> None:
    """A forecast an OpenAI ``SandboxAgent`` computed with its ``exec_command`` was scored a
    refusal (``bf3-cantdo-01``): the names were listed here by hand and missed it. They are the
    harness's own lists, so a shell it lists counts with no second edit here."""
    assert {*SHELLS, *CAPABILITY_SHELLS} <= cx.RAN_CODE
    assert "exec_command" in cx.RAN_CODE


class _Record:
    def __init__(self, run_id: str, status: Any, output: Any = None) -> None:
        self.run_id, self.status, self.output = run_id, status, output


class _Runs:
    """A run store stand-in: a turn's child runs and the records ``get`` reads, changed by the
    test as the harness would change them."""

    def __init__(self, children: dict[str, list[_Record]]) -> None:
        self.children = children
        self.records = {c.run_id: c for cs in children.values() for c in cs}

    async def iterate(self, *, parent_run_id: str) -> Any:
        for child in self.children.get(parent_run_id, []):
            yield child

    async def get(self, run_id: str) -> Any:
        return self.records.get(run_id)


async def test_a_turn_waits_for_its_background_run_and_scores_the_delivered_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """native-subagent on Claude Code: the CLI ran the sub-agent in the background, so the
    turn ended "it's running in the background" and the harness was closed on it. The turn
    now waits (bounded) for the child run left at work, then for the turn of the chat's own
    that tells its outcome, and its answer is the turn's too."""
    from trellis.contracts import RunStatus

    monkeypatch.setattr(cx, "BACKGROUND_POLL", 0.01)
    child = _Record("run_child", RunStatus.RUNNING)
    runs = _Runs({"run_turn": [child]})
    notified: list[str] = []

    async def harness_delivers() -> None:
        await asyncio.sleep(0.05)
        child.status = RunStatus.SUCCESS
        runs.records["run_told"] = _Record("run_told", RunStatus.RUNNING)
        notified.append("run_told")
        await asyncio.sleep(0.05)
        runs.records["run_told"].status = RunStatus.SUCCESS
        runs.records["run_told"].output = "SKU-00012 has 156 units on hand."

    task = asyncio.create_task(harness_delivers())
    said = await cx.background_reply(runs, "run_turn", notified, 0, seconds=5)
    await task
    assert said == "SKU-00012 has 156 units on hand."
    # nothing left at work (a child that ended, or one paused on a person): no wait
    done = _Runs({"run_turn": [_Record("a", RunStatus.SUCCESS), _Record("b", RunStatus.PAUSED)]})
    assert await cx.background_reply(done, "run_turn", [], 0, seconds=5) is None
    # still at work when the wait runs out: nothing is made up
    stuck = _Runs({"run_turn": [_Record("c", RunStatus.RUNNING)]})
    assert await cx.background_reply(stuck, "run_turn", [], 0, seconds=0.1) is None
