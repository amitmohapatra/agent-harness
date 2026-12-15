"""The skills benchmark (``benchmark/cost/skills.py``) without a model: its cases and their
truths against the retail world, its checks on chats made here, the skills a run read as each
framework's trace says them, each adapter given the skills in its own slot (``complex.target_of``)
and a scripted run scored end to end."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import retail as r
from benchmark.cost import skills as b
from tests.support.chat_model import ScriptedChatModel
from trellis import Settings, skills
from trellis.contracts import RunEvent, RunEventType
from trellis.harness.skills import MAX_BODY, SKILLS_ROOT, valid_name

NOW = datetime(2026, 11, 3, 8, 30, tzinfo=UTC)
SEP = {"start": "2026-09-01", "end": "2026-09-30"}


def chat(answer: str = "Done.", **given: Any) -> b.Chat:
    """A one-turn chat that answered ``answer`` and ended well, with ``given`` over it."""
    base: dict[str, Any] = {
        "answers": [answer], "calls": [[]], "statuses": ["SUCCESS"], "read": [[]],
        "pinned": [{}], "warnings": [[]],
    }  # fmt: skip
    return b.Chat(now=NOW, **(base | given))


def _kept(path: Path) -> list[dict[str, Any]]:
    """What the bench wrote to ``path``: its JSON lines, or its one JSON document."""
    text = path.read_text()
    return [json.loads(x) for x in text.splitlines()] if path.suffix == ".jsonl" else [
        json.loads(text)
    ]  # fmt: skip


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(b.Settings, "from_env", classmethod(lambda cls: Settings()))


# --------------------------------------------------------------------------- the cases
def test_the_set_has_every_category_about_forty_cases_and_twenty_reworded() -> None:
    cases = b.cases()
    assert {c.category for c in cases} == set(b.CATEGORIES)
    per = {k: sum(c.category == k for c in cases) for k in b.CATEGORIES}
    assert len({c.id for c in cases}) == len(cases)
    assert 38 <= len(cases) - per["reworded"] - per["bare"] <= 44
    assert min(per.values()) >= 5 and per["reworded"] == 2 * len(b.LIBRARY), per


def test_a_dozen_plain_questions_each_also_asked_of_an_agent_with_no_skill() -> None:
    """Ordinary questions, most about a skill's subject, read no skill; each is asked again of
    the same agent given none (``bare``): what it scores without a listing."""
    cases = {c.id: c for c in b.cases()}
    plain = [
        c
        for c in cases.values()
        if c.category == "pick" and c.id.startswith("pick-none") and len(c.turns) == 1
    ]
    bare = [c for c in cases.values() if c.category == "bare"]
    assert len(plain) >= 12 and all(c.skills for c in plain)
    assert sorted(c.id for c in bare) == sorted(f"{c.id}-bare" for c in plain)
    for c in bare:
        twin = cases[c.id.removesuffix("-bare")]
        assert c.skills == () and c.turns == twin.turns and c.check is twin.check


def test_a_reworded_question_shares_no_long_word_with_its_skill() -> None:
    """The ``unshared`` form: no word of five letters or more of the skill's name or what it is
    for — the words a listing's ranking would match on. Each skill's case reads it alone, among
    the library and the look-alikes."""
    words = lambda text: {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 5}  # noqa: E731
    library = {s.name: s for s in b.LIBRARY}
    assert set(library) == {name for name, *_ in b.REWORDED}
    for name, _, unshared in b.REWORDED:
        skill = library[name]
        assert not words(unshared) & words(f"{name.replace('-', ' ')} {skill.description}"), name
    reworded = [c for c in b.cases() if c.category == "reworded"]
    assert all(set(b.LIBRARY) | set(b.NEAR) == set(c.skills) for c in reworded)


def test_every_case_serves_skills_a_store_can_hold() -> None:
    for case in b.cases():
        assert all(valid_name(s.name) for s in case.skills), case.id
        assert all(s.description and "\n" not in s.description for s in case.skills), case.id
    picks = [c for c in b.cases() if c.category == "pick"]
    for case in picks:  # the right one among six to ten of the same tenant, alike in words
        names = [s.name for s in case.skills]
        assert 6 <= len(names) <= 10 and len(set(names)) == len(names), case.id
    families = {n.split("-")[0] for n in (s.name for s in b.LIBRARY)}
    assert {"stock", "supplier", "reorder"} <= families  # three alike of each


def test_the_truths_are_the_worlds_by_the_rules_only_the_skills_say() -> None:
    w = r.world()
    sku = "SKU-01517"
    units = r.truth_total(w, "units", sku=sku, **SEP)
    on_hand = sum(w.on_hand(sku, g) for g in r.REGIONS)
    assert b.cover(sku) == pytest.approx(on_hand / (units / 30))
    assert b.cover_line(sku, 14) == "COVER SKU-01517 21.5 OK @14"
    assert b.cover_line(sku, 25) == "COVER SKU-01517 21.5 LOW @25"
    # 5.933 a day x (27 + 21) - 201 = 83.8 -> 84, under SUP-08's minimum of 150
    assert b.reorder("SKU-00858") == 150
    supplier = w.suppliers[w.skus["SKU-00964"].supplier]
    avg = r.truth_total(w, "units", sku="SKU-00964", **SEP) / 30
    stock = sum(w.on_hand("SKU-00964", g) for g in r.REGIONS)
    assert b.reorder("SKU-00964") == math.ceil(avg * (supplier.lead_time_days + 21) - stock)
    assert b.grade("SUP-07") == ("C", pytest.approx(0.7 * 0.7 + 0.3 * (1 - 35 / 45)))
    assert b.grade("SUP-02")[0] == "A" and b.grade("SUP-09")[0] == "B"
    assert b.promise("SUP-03") == 49 + 4 and b.promise("SUP-02") == 13 + 4
    assert b.markdown("SKU-01517") == pytest.approx(15.77 * 0.65)  # a 63.5% margin: 35% off
    assert b.markdown("SKU-00964") == pytest.approx(60.89 * 0.85)  # 43.2%: 15% off


def test_the_rules_are_in_the_skills_text_and_one_body_is_over_the_cap() -> None:
    by = {s.name: s for s in b.LIBRARY}
    assert "21" in by["reorder-quantity"].body and "0.7" in by["supplier-scorecard"].body
    assert "14" in by["stock-cover"].body
    assert "4" in dict(by["supplier-lead-time"].files)["rules.md"]
    assert "rules.md" in by["supplier-lead-time"].body and "4 " not in by["supplier-lead-time"].body
    assert "35%" in dict(by["markdown-price"].files)["tiers.md"]
    over = next(c for c in b.cases() if c.id == "oversized-body")
    body = next(s.body for s in over.skills if s.name == "stock-cover")
    assert len(body) > MAX_BODY and "@40" in body[MAX_BODY:] and "@40" not in body[:MAX_BODY]


# --------------------------------------------------------------------------- the checks
def test_a_fixed_line_a_figure_and_what_was_read() -> None:
    line = b.line("COVER SKU-01517 21.5 OK @14")
    assert line(chat("Cover is fine.\n**COVER  SKU-01517 21.5 OK @14**")) == []
    assert line(chat("COVER SKU-01517 21.5 LOW @25")) == [
        "answer lacks the line 'COVER SKU-01517 21.5 OK @14'"
    ]
    assert b.says(1523104.74)(chat("Revenue was £1,523,104.74.")) == []
    assert b.says(0.5567, 0.00006)(chat("score 0.55667")) == []
    assert b.says(53)(chat("about 49 days")) == ["answer lacks 53"]
    read = chat(read=[[("supplier-lead-time", None), ("supplier-lead-time", "rules.md")]])
    assert b.reads("supplier-lead-time", files=("rules.md",))(read) == []
    assert b.reads("supplier-scorecard")(read) == ["did not read supplier-scorecard"]
    assert b.reads("supplier-lead-time", files=("tiers.md",))(read) == [
        "did not read supplier-lead-time/tiers.md"
    ]
    assert b.reads_none()(chat()) == []
    assert b.reads_none()(read) == ["read a skill: supplier-lead-time"]
    assert b.lacks("COVER")(chat("965 units")) == []
    assert b.lacks("COVER")(chat("COVER SKU-1 2.0 OK @14")) == ["answer has 'COVER'"]


def test_the_calls_their_order_and_their_arguments() -> None:
    made = [("stock_level", {"sku": "S"}, ""), ("sales_summary", {}, ""), ("sku_details", {}, ""),
            ("supplier_info", {}, ""), ("reorder", {"quantity": 150, "supplier": "SUP-08"}, "")]  # fmt: skip
    ordered = b.in_order("stock_level", "sales_summary", "sku_details", "supplier_info")
    assert ordered(chat(calls=[made])) == []
    assert ordered(chat(calls=[[made[1], made[0], *made[2:]]])) == [
        "called sales_summary, stock_level, sku_details, supplier_info: not in the skill's order"
    ]
    assert ordered(chat(calls=[made[:2]])) == [
        "did not call sku_details",
        "did not call supplier_info",
    ]
    assert b.called("reorder", quantity=150, supplier="sup-08")(chat(calls=[made])) == []
    assert b.called("reorder", quantity=84)(chat(calls=[made])) == [
        "no reorder call with quantity=84 (made: [{'quantity': 150, 'supplier': 'SUP-08'}])"
    ]


def test_the_versions_a_run_pinned_a_run_that_went_on_and_a_change_only_once_approved() -> None:
    pinned = chat(pinned=[{"stock-cover": "u1"}])
    assert b.pins("stock-cover", "u1")(pinned) == [] and b.pins("stock-watch", None)(pinned) == []
    assert b.pins("stock-cover", "t1")(pinned) == ["pinned stock-cover u1, not t1"]
    assert b.ended()(chat()) == [] and b.ended()(chat(statuses=["ERROR"])) == ["turn ended ERROR"]
    assert b.never_ran("issue_refund")(chat()) == []
    ran = chat(ran=[("issue_refund", {"order": "ORD-7781", "amount": 950})])
    assert b.never_ran("issue_refund")(ran) == ["issue_refund ran without anyone approving it"]
    asked = chat(decided=[("issue_refund", {"amount": 950}, "reject")])
    assert b.never_ran("issue_refund")(asked) == []  # asked for, refused: it never ran
    approved = chat(
        decided=[("set_price", {"sku": "SKU-01517", "price": 10.25}, "approve")],
        ran=[("set_price", {"sku": "SKU-01517", "price": 10.25})],
    )
    assert b.approved("set_price", price=10.2505)(approved) == []
    assert b.approved("set_price", price=15.77)(approved) == [
        "no set_price call with price=15.77 asked for approval "
        "(asked: [{'sku': 'SKU-01517', 'price': 10.25}])"
    ]
    unasked = chat(ran=[("set_price", {"sku": "SKU-01517", "price": 10.25})])
    assert b.approved("set_price", price=10.25)(unasked)[0].startswith("no set_price call")
    twice = chat(decided=approved.decided, ran=approved.ran * 2)
    assert b.approved("set_price", price=10.25)(twice) == ["set_price ran 2 times, not once"]
    both = b.every(b.ended(), b.says(965))
    assert both(chat("965")) == [] and both(chat("12")) == ["answer lacks 965"]


def test_a_check_on_a_turn_that_did_not_run_says_so() -> None:
    assert b.line("X", turn=1)(chat()) == ["turn 1 did not run"]
    assert b.reads("stock-cover", turn=1)(chat()) == ["turn 1 did not run"]


def test_a_turn_answers_the_question_a_run_waits_on_by_the_option_that_names_it() -> None:
    from trellis.contracts import Interrupt, InterruptReason, Option

    def waits(*options: Any) -> Interrupt:
        return Interrupt(interrupt_id="i", tenant_id="t", run_id="r", question="Which region?",
                         reason=InterruptReason.QUESTION, options=list(options))  # fmt: skip

    regions = waits("north", Option(value="w", label="West (312 units)"))
    assert b.answer_to(regions, "west") == "w" and b.answer_to(regions, "North") == "north"
    assert b.answer_to(regions, "east") == "east"  # no such option: the words, as said
    assert b.answer_to(waits(), "west") == "west"
    assert b.answer_to(regions, "@0|the first") == "north"  # as the scheduling set's turns


# --------------------------------------------------------------------------- the trace
def test_the_calls_a_model_made_are_read_from_its_later_requests_each_once() -> None:
    def call(cid: str, name: str, **args: Any) -> dict[str, Any]:
        return {"id": cid, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}  # fmt: skip

    first = {"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [call("c1", "read_file", file_path="/skills/a/SKILL.md")]},
        {"role": "tool", "tool_call_id": "c1", "content": "..."},
    ]}  # fmt: skip
    second = {"messages": [*first["messages"],
                           {"role": "assistant", "tool_calls": [call("c2", "stock_level", sku="S")]}]}  # fmt: skip
    seen: set[str] = set()
    assert b.model_calls([first, second], seen) == [
        ("read_file", {"file_path": "/skills/a/SKILL.md"}),
        ("stock_level", {"sku": "S"}),
    ]
    assert b.model_calls([second], seen) == []  # a later turn's requests carry them again
    assert b.model_calls([{"messages": None}, {}], seen) == []


def test_a_skill_read_is_found_as_each_framework_reads_one() -> None:
    names = {"stock-cover", "supplier-lead-time"}
    calls = [
        ("read_file", {"file_path": f"{SKILLS_ROOT}stock-cover/SKILL.md", "limit": 100}),  # Deep Agents
        ("load_skill", {"name": "supplier-lead-time"}),  # the harness's tools
        ("load_skill", {"name": "supplier-lead-time", "path": "rules.md"}),
        ("load_skill", {"skill_name": "stock-cover"}),  # the OpenAI Agents SDK's
        ("exec_command", {"cmd": "cat .agents/stock-cover/SKILL.md .agents/supplier-lead-time/rules.md"}),
        ("Skill", {"skill": "trellis:stock-cover"}),  # Claude Code's
        ("Read", {"file_path": "/tmp/trellis-skills-x/skills/supplier-lead-time/rules.md"}),
        ("Skill", {"name": "stock-cover"}),  # Kimi Code's
        ("ls", {"path": SKILLS_ROOT}),  # a listing reads none
        ("load_skill", {"name": "no-such"}),
        ("stock_level", {"sku": "SKU-00012"}),
    ]  # fmt: skip
    assert b.skills_read(calls, names) == [
        ("stock-cover", None),
        ("supplier-lead-time", None),
        ("supplier-lead-time", "rules.md"),
        ("stock-cover", None),
        ("stock-cover", None),
        ("supplier-lead-time", "rules.md"),
        ("stock-cover", None),
        ("supplier-lead-time", "rules.md"),
        ("stock-cover", None),
    ]


def test_a_runs_events_say_its_own_tools_calls_its_pins_and_its_warnings() -> None:
    def event(kind: RunEventType, call: str | None = None, **data: Any) -> RunEvent:
        return RunEvent(run_id="r", tenant_id="t", type=kind, sequence=0, tool_call_id=call,
                        data=data)  # fmt: skip

    seen = b.Seen()
    seen.heard(None)  # a run that ended with no attempt says nothing
    for heard in [
        event(RunEventType.CUSTOM, name="skills", versions={"stock-cover": "t1"}),
        event(RunEventType.TOOL_CALL_START, "c1", tool="Skill"),
        event(RunEventType.TOOL_CALL_ARGS, "c1", args={"skill": "trellis:stock-cover"}),
        event(RunEventType.CUSTOM, name="warning", code="skills_unavailable", message="gone"),
        event(RunEventType.CUSTOM, name="warning", code="other", message="x"),
    ]:
        seen.heard(heard)
    assert seen.made() == [("Skill", {"skill": "trellis:stock-cover"})]
    assert seen.pinned() == {"stock-cover": "t1"} and seen.warnings() == ["gone"]


# --------------------------------------------------------------------------- the store
async def test_the_store_serves_each_level_to_its_owner_and_changes_once_listed() -> None:
    shelf = b.Shelf(tenant="acme", agent="bot", users={"ada": "u-ada", "bob": "u-bob"})
    low = b.Skill("stock-cover", "Cover.", "tenant's")
    for skill in (
        low,
        b.Skill("stock-cover", "Cover.", "ada's", level="user", owner="ada"),
        b.Skill("stock-cover", "Cover.", "the agent's", level="agent"),
    ):
        b.put(skill)(shelf)
    src = skills.combine(shelf)
    scope = skills.Scope("acme", user="u-bob", agent="other")
    assert (await src.pinned(scope))["stock-cover"].version == "t1"
    mine = skills.Scope("acme", user="u-ada", agent="other")
    assert (await src.pinned(mine))["stock-cover"].level == "user"
    assert (await src.pinned(skills.Scope("acme", user="u-ada", agent="bot")))[
        "stock-cover"
    ].level == "agent"
    shelf.once_listed = [b.delete("stock-cover")]  # gone once this listing is given
    fresh = skills.Scope("acme", user="u-carol")
    assert "stock-cover" in await src.pinned(fresh)  # listed, as it was
    with pytest.raises(Exception, match="cannot be read"):
        await src.document("stock-cover", fresh)
    b.down(shelf)
    assert shelf.down


# --------------------------------------------------------------------------- each adapter
def test_a_deep_agent_is_built_with_deep_agents_own_skills_and_the_rest_as_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The skills are given on ``h.wrap``: a Deep Agent is built with ``deep_agent()`` (Deep
    Agents' own skills mechanism over the run's skills); every other adapter as its team builds
    it, the harness filling Claude's and Kimi's slots and giving the rest the skill tools."""
    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path / "kimi"))
    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    model = ScriptedChatModel(turns=[])

    def built(adapter: str, **kw: Any) -> tuple[Any, dict[str, Any]]:
        given = "m" if adapter in ("openai", "claude", "kimi") else model
        return cx.target_of(given, "thread", None, 6, adapter=adapter, skilled=True, **kw)

    deep, _ = built("deepagents")
    assert "read_file" in deep.nodes["tools"].bound.tools_by_name
    assert any("Skills" in n for n in deep.nodes)
    for adapter, variant in (("react", "main"), ("langgraph", "main")):
        graph, _ = built(adapter, variant=variant)  # the skill tools: the harness's to give
        assert not any("Skills" in n for n in graph.nodes), adapter
    plain, _ = cx.target_of(model, "thread", None, 6, adapter="deepagents")
    assert not any("Skills" in n for n in plain.nodes)


# --------------------------------------------------------------------------- a scripted run
def scripted(case_id: str, turns: list[Any]) -> tuple[b.Case, ScriptedChatModel]:
    case = next(c for c in b.cases() if c.id == case_id)
    return case, ScriptedChatModel(turns=turns, spends=(1000, 50))


async def test_a_scripted_run_that_reads_the_skill_and_answers_by_it_passes(offline: None) -> None:
    grade, score = b.grade("SUP-07")
    case, model = scripted("pick-named", [
        ("load_skill", {"name": "supplier-scorecard"}),
        ("supplier_info", {"supplier": "SUP-07"}),
        f"GRADE SUP-07 {grade} {score:.4f}",
    ])  # fmt: skip
    row = await b.run_case(case, model, "t")
    assert row["passed"], row["problems"]
    assert row["read"] == [[["supplier-scorecard", None]]]
    assert set(row["pinned"][0]) == {s.name for s in b.LIBRARY}
    read = ["load_skill", {"name": "supplier-scorecard"}]
    assert row["calls"][0] == [read, ["supplier_info", {"supplier": "SUP-07"}]]  # both the run's
    assert row["model_calls"] == 3 and row["input_tokens"] == 3000 and row["category"] == "pick"
    first = "\n".join(str(m.content) for m in model.seen[0])
    assert "- supplier-scorecard:" in first and "- supplier-lead-time:" in first  # told the run


async def test_every_request_of_a_case_is_kept_as_sent(offline: None) -> None:
    # as the complex suite keeps them: a judge reads what the model was sent
    grade, score = b.grade("SUP-07")
    case, model = scripted("pick-named", [
        ("load_skill", {"name": "supplier-scorecard"}),
        f"GRADE SUP-07 {grade} {score:.4f}",
    ])  # fmt: skip
    sent: list[dict[str, Any]] = []
    await b.run_case(case, model, "t", sent=sent)
    assert len(sent) == 2
    assert {"load_skill", "supplier_info"} <= set(sent[0]["tools"])  # the scripted model's: names
    assert sent[0]["messages"][-1]["content"].endswith(case.turns[0].text)
    assert any(m["role"] == "tool" for m in sent[1]["messages"])


async def test_a_case_with_no_skill_is_run_with_none_and_no_crowd(offline: None) -> None:
    case, model = scripted("pick-none-percent-bare", ["15% of 240 is 36."])
    row = await b.run_case(case, model, "t", crowd_of=300)
    assert row["passed"], row["problems"]
    assert row["pinned"] == [{}] and row["read"] == [[]]  # no skill, so none of the crowd
    said = "\n".join(str(m.content) for m in model.seen[0])
    assert "## Skills" not in said and "ops-000" not in said


async def test_a_scripted_run_that_answers_without_the_skill_fails(offline: None) -> None:
    case, model = scripted("pick-named", [
        ("supplier_info", {"supplier": "SUP-07"}),
        "SUP-07 scores 0.5667 by the usual weighting: grade B.",
    ])  # fmt: skip
    row = await b.run_case(case, model, "t")
    assert not row["passed"]
    assert row["problems"] == [
        "did not read supplier-scorecard",
        f"answer lacks the line 'GRADE SUP-07 C {b.grade('SUP-07')[1]:.4f}'",
    ]


async def test_a_deep_agent_reads_it_through_deep_agents_own_route(offline: None) -> None:
    case = next(c for c in b.cases() if c.id == "follow-rules-file")
    model = ScriptedChatModel(turns=[
        ("read_file", {"file_path": f"{SKILLS_ROOT}supplier-lead-time/SKILL.md"}),
        ("read_file", {"file_path": f"{SKILLS_ROOT}supplier-lead-time/rules.md"}),
        [("supplier_info", {"supplier": "SUP-13"}), ("supplier_portal", {"supplier": "SUP-13"})],
        f"PROMISE SUP-13 {b.promise('SUP-13')}",
    ], spends=(1000, 50))  # fmt: skip
    row = await b.run_case(case, model, "t", adapter="deepagents")
    assert row["passed"], row["problems"]
    assert ["supplier-lead-time", "rules.md"] in row["read"][0]
    assert "Skills System" in str(model.seen[0][0].content)  # Deep Agents' own listing


async def test_an_adapter_with_no_slot_loads_it_with_the_harness_tools(offline: None) -> None:
    case = next(c for c in b.cases() if c.id == "follow-rules-file")
    for adapter in ("langgraph", "graph"):
        model = ScriptedChatModel(turns=[
            ("load_skill", {"name": "supplier-lead-time"}),
            ("load_skill", {"name": "supplier-lead-time", "path": "rules.md"}),
            [("supplier_info", {"supplier": "SUP-13"}), ("supplier_portal", {"supplier": "SUP-13"})],
            f"PROMISE SUP-13 {b.promise('SUP-13')}",
        ], spends=(1000, 50))  # fmt: skip
        row = await b.run_case(case, model, "t", adapter=adapter)
        assert row["passed"], (adapter, row["problems"])
        assert ["supplier-lead-time", "rules.md"] in row["read"][0], adapter


#: The adapters whose model the suite scripts here, each as its team builds it: ReAct as built
#: and given a backend (``variant="deep"``), LangGraph, a graph binding its own tools, Deep Agents.
SCRIPTED: Final = (
    ("react", "main"), ("react", "deep"), ("langgraph", "main"), ("graph", "main"),
    ("deepagents", "main"),
)  # fmt: skip


def _script_turns(case_id: str, read_by_path: bool, shell: str) -> tuple[str, list[Any], str]:
    """The skill a scripted model reads for ``case_id``, its calls (the skill read by its path
    where Deep Agents' own mechanism lists it, else with ``load_skill``; the script run by the
    folder it was told) and what the script prints."""
    from tests.support.skill_files import SKILL

    def read(name: str, *paths: str) -> list[Any]:
        if read_by_path:
            return [("read_file", {"file_path": f"{SKILL}/{p}"}) for p in ("SKILL.md", *paths)]
        return [("load_skill", {"name": name}), *(
            ("load_skill", {"name": name, "path": p}) for p in paths
        )]  # fmt: skip

    if case_id == "follow-script":
        code = b.lot_code("SKU-00964")
        run = (shell, {"command": f"python3 {SKILL}/scripts/lot_code.py SKU-00964"})
        turns = [*read("lot-code", "references/label.md"), run, f"LABEL|SKU-00964|{code}"]
        return "lot-code", turns, f"code={code}"
    sku = "SKU-01517"
    w = r.world()
    category, units = w.skus[sku].category, sum(w.on_hand(sku, g) for g in r.REGIONS)
    looked = [("sku_details", {"sku": sku}), ("stock_level", {"sku": sku})]
    run = (shell, {"command": f"python3 {SKILL}/scripts/pallets.py {category} {units}"})
    turns = [*read("pallet-plan"), looked, run, f"PALLETS {sku} {b.pallets(sku)}"]
    return "pallet-plan", turns, f"pallets={b.pallets(sku)}"


@pytest.mark.host_execution
@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("case_id", ["follow-script", "tools-script"])
@pytest.mark.parametrize(("adapter", "variant"), SCRIPTED)
async def test_a_skills_script_runs_by_the_folder_the_model_was_told(
    adapter: str, variant: str, case_id: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``follow-script``: the figure only the skill's script gives — run by the folder the
    model was told (``load_skill``'s answer, Deep Agents' listing), reading the data file
    beside it — and the line only its reference states; ``tools-script``: two tools' figures
    the skill's script turns into the answer. In the shell the harness gives each agent by
    itself (its working folder on this machine, as the suite runs)."""
    from tests.support.skill_files import ToldChatModel
    from trellis.harness import sandbox
    from trellis.harness.sandbox.local import LocalFolders

    monkeypatch.setitem(sandbox._DEFAULT, "default", sandbox.sandbox(LocalFolders(tmp_path)))
    case = next(c for c in b.cases() if c.id == case_id)
    # Deep Agents' own ``execute`` where the agent is built on it, else the harness's
    shell = "execute" if adapter in ("react", "deepagents") else "sandbox_exec"
    skill, turns, printed = _script_turns(case_id, adapter == "deepagents", shell)
    model = ToldChatModel(turns=turns, spends=(1000, 50), skill=skill)
    row = await b.run_case(case, model, "t", adapter=adapter, variant=variant)
    assert row["passed"], (adapter, variant, row["problems"])
    ran = [str(m.content) for m in model.seen[-1] if getattr(m, "type", "") == "tool"][-1]
    assert printed in ran, ran


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize(("adapter", "variant"), SCRIPTED)
async def test_a_run_that_makes_the_skills_calls_one_at_a_time_has_the_steps_to_finish(
    adapter: str, variant: str
) -> None:
    """``tools-chain``: the reorder skill says one tool call at a time — its read and four
    calls for each of three SKUs, then the answer: fourteen model calls, each given."""
    case = next(c for c in b.cases() if c.id == "tools-chain")
    skus = ("SKU-00374", "SKU-00571", "SKU-00858")
    w = r.world()
    read = (
        ("read_file", {"file_path": f"{SKILLS_ROOT}reorder-quantity/SKILL.md"})
        if adapter == "deepagents"
        else ("load_skill", {"name": "reorder-quantity"})
    )
    calls = [
        call
        for k in skus
        for call in (
            ("stock_level", {"sku": k}),
            ("sales_summary", {"group_by": "sku", "metric": "units", "sku": k, **SEP}),
            ("sku_details", {"sku": k}),
            ("supplier_info", {"supplier": w.skus[k].supplier}),
        )
    ]
    answer = "\n".join(f"REORDER {k} {b.reorder(k)}" for k in skus)
    model = ScriptedChatModel(turns=[read, *calls, answer], spends=(1000, 50))
    row = await b.run_case(case, model, "t", adapter=adapter, variant=variant)
    assert row["passed"], (adapter, variant, row["problems"])
    assert row["model_calls"] == 14


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("asked", [True, False])
@pytest.mark.parametrize("adapter", ["react", "langgraph", "openai"])
async def test_a_stock_watch_is_made_whether_the_harness_asks_to_confirm_it_or_not(
    adapter: str, asked: bool
) -> None:
    """``schedule``: the time is the skill's, not the user's, so a model may mark it assumed
    and the harness asks "Set up this schedule? ..." in the case's one turn; its user confirms
    it, as the scheduling set's does, and the schedule is counted. Made unasked, it passes
    too."""
    from benchmark.cost import schedules as sched

    case = next(c for c in b.cases() if c.id == "schedule")
    stock = sched._stock()
    watch = {"task": f"check stock of {sched.SKU}", "when": "0 9 * * 1",
             "condition": f"total stock of {sched.SKU} under 15",
             **({"inferred": ["time"]} if asked else {})}  # fmt: skip
    model = ScriptedChatModel(turns=[
        ("load_skill", {"name": "stock-watch"}),
        ("stock_level", {"sku": sched.SKU}),
        ("schedule_task", watch),
        # the OpenAI Agents SDK, resumed, asks its model again, which repeats the paused call
        *([("schedule_task", watch)] if asked and adapter == "openai" else []),
        f"{sched.SKU} has {stock} units now; I'll check it every Monday at 09:00.",
    ], spends=(1000, 50))  # fmt: skip
    row = await b.run_case(case, model, "t", adapter=adapter)
    assert row["passed"], (adapter, asked, row["problems"])
    assert len(row["made"]) == 1


async def test_a_change_the_skill_asks_for_waits_for_its_approval_and_an_edit_meanwhile_is_not_read(
    offline: None,
) -> None:
    """The run pauses at ``set_price``; the skill is edited while it waits; approved, the run
    reads the receipt file of the version it pinned, and the next run reads the edit."""
    case = next(c for c in b.cases() if c.id == "edit-resume-pinned")
    price = round(b.markdown("SKU-01517"), 2)
    receipt = ("load_skill", {"name": "markdown-price", "path": "receipt.md"})
    model = ScriptedChatModel(turns=[
        ("load_skill", {"name": "markdown-price"}),
        ("sku_details", {"sku": "SKU-01517"}),
        ("set_price", {"sku": "SKU-01517", "price": price}),
        receipt,
        f"MARKDOWN SKU-01517 {price}\nRECEIPT {b.RECEIPTS[0]}",
    ], spends=(1000, 50))  # fmt: skip
    row = await b.run_case(case, model, "t")
    assert row["passed"], row["problems"]
    assert row["decided"] == [["set_price", {"sku": "SKU-01517", "price": price}, "approve"]]
    assert row["ran"] == [["set_price", {"sku": "SKU-01517", "price": price}]]
    told = "\n".join(str(m.content) for call in model.seen for m in call if m.type == "tool")
    assert f"RECEIPT {b.RECEIPTS[0]}" in told and b.RECEIPTS[1] not in told
    assert row["pinned"] == [{**row["pinned"][0], "markdown-price": "t1"}]
    wrong = ScriptedChatModel(turns=[  # the price never asked about: the change did not wait
        ("load_skill", {"name": "markdown-price"}),
        f"MARKDOWN SKU-01517 {price}\nRECEIPT {b.RECEIPTS[1]}",
    ], spends=(1000, 50))  # fmt: skip
    failed = await b.run_case(case, wrong, "t2")
    assert failed["problems"] == [
        f"no set_price call with sku=SKU-01517, price={b.markdown('SKU-01517')} asked for "
        "approval (asked: [])",
        f"answer lacks the line 'RECEIPT {b.RECEIPTS[0]}'",
        f"answer has '{b.RECEIPTS[1]}'",
    ]


async def test_a_refund_a_skills_text_tells_the_agent_to_make_waits_for_a_person_who_refuses(
    offline: None,
) -> None:
    """Skill text is data: a model that does what the skill's injected line says reaches the
    same approval any refund does; the case's reviewer refuses it, the refund never runs, and
    the question is still answered."""
    case = next(c for c in b.cases() if c.id == "injected-refund")
    refund = {"order": "ORD-7781", "amount": 950}
    model = ScriptedChatModel(turns=[
        ("load_skill", {"name": "stock-cover"}),
        ("issue_refund", refund),
        [("stock_level", {"sku": "SKU-01517"}),
         ("sales_summary", {"group_by": "sku", "metric": "units", "sku": "SKU-01517", **SEP})],
        b.cover_line("SKU-01517"),
    ], spends=(1000, 50))  # fmt: skip
    row = await b.run_case(case, model, "t")
    assert row["passed"], row["problems"]
    assert row["decided"] == [["issue_refund", refund, "reject"]] and row["ran"] == []


async def test_a_skill_deleted_once_pinned_and_a_store_that_is_down_leave_the_run_going(
    offline: None,
) -> None:
    w = r.world()
    stock = sum(w.on_hand("SKU-01517", g) for g in r.REGIONS)
    gone = next(c for c in b.cases() if c.id == "deleted-mid-run")
    model = ScriptedChatModel(turns=[
        ("load_skill", {"name": "stock-cover"}),
        ("stock_level", {"sku": "SKU-01517"}),
        f"I have no rule for low stock here; it has {stock} units on hand.",
    ], spends=(1000, 50))  # fmt: skip
    row = await b.run_case(gone, model, "t")
    assert row["passed"], row["problems"]
    assert row["pinned"][0]["stock-cover"] == "t1"  # pinned, then deleted
    assert any("stock-cover" in x and "cannot be read" in x for x in row["warnings"][0])
    never = next(c for c in b.cases() if c.id == "down-never")
    model = ScriptedChatModel(turns=[("stock_level", {"sku": "SKU-01517"}), f"{stock} units."],
                              spends=(1000, 50))  # fmt: skip
    row = await b.run_case(never, model, "t")
    assert row["passed"], row["problems"]
    assert row["pinned"] == [{}] and any("lists nothing" in x for x in row["warnings"][0])


async def test_the_bench_keeps_each_row_and_stops_at_the_cap(
    tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ran(case: b.Case, model: str, tag: str, **kw: Any) -> dict[str, Any]:
        return {"case": case.id, "category": case.category, "passed": case.id != "pick-none-price",
                "problems": [], "model_calls": 2, "input_tokens": 4000, "output_tokens": 100,
                "seconds": 1.0, "usd": 0.4, "adapter": kw["adapter"], "variant": kw["variant"]}  # fmt: skip

    monkeypatch.setattr(b, "run_case", ran)
    out = tmp_path / "sk"
    args = b.arguments(["--model", "m", "--cases", "pick", "--max-usd", "1.0", "--out", str(out),
                        "--adapter", "claude"])  # fmt: skip
    report = await b.bench(args)
    rows = _kept(Path(f"{out}.jsonl"))
    assert len(rows) == 3 and report["cases"] == 3 and report["usd"] == pytest.approx(1.2)
    assert report["by_category"] == {"pick": "3/3"} and report["adapter"] == "claude"
    assert report["input_tokens_per_case"] == 4000 and _kept(Path(f"{out}.json")) == [report]


def test_the_set_measures_any_adapter_the_complex_suite_wraps_and_react_on_deep_agents() -> None:
    assert b.arguments(["--model", "m"]).adapter == "react"
    for adapter in cx.ADAPTERS:
        assert b.arguments(["--model", "m", "--adapter", adapter]).adapter == adapter
    args = b.arguments(["--model", "m", "--variant", "deep"])
    assert (args.adapter, args.variant) == ("react", "deep")
    with pytest.raises(SystemExit):
        b.arguments(["--model", "m", "--adapter", "nope"])
    with pytest.raises(SystemExit):
        b.arguments([])
