"""The free proof of the ``complex`` suite's ``native``, ``hitl``, ``hitl_end`` and ``layers``
cases (``benchmark.cost.native``): every case on every arm of the round, its model scripted —
the LangChain and OpenAI arms on the suite's own scripted model, Claude Code on the repo's
scripted CLI (``tests/support/fake_claude_cli.py``), Kimi Code on the scripted ACP agent
(``tests/support/fake_acp_agent.py``). No model is called and no real CLI is started.

Each case: the run ends as the table says, its outcome is scored, ``feature_used`` is on when
the scripted model uses the feature and off when the same case is scripted without it, and an
arm whose framework does not offer the feature is a ``not_applicable`` row that says so."""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import native, native_surface
from benchmark.cost import run as runner
from trellis import Settings
from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

A, B = native.A, native.B
SUPPORT: Final = Path(__file__).resolve().parents[1] / "support"
FAKE_ACP: Final = str(SUPPORT / "fake_acp_agent.py")
CASES: Final = ("native", "hitl", "hitl_end", "layers")
OURS: Final = ("native", "hitl", "hitl_end", "layers")
#: The arms whose model the suite's scripted model plays (``--adapter``, ``--variant``).
LANGCHAIN_OPENAI: Final = {
    "react": ("react", "main"),
    "react-deep": ("react", "deep"),
    "langgraph": ("langgraph", "main"),
    "graph": ("graph", "main"),
    "deepagents": ("deepagents", "main"),
    "openai": ("openai", "main"),
}

#: How each applicable case ends on each arm, scripted: the turns' statuses, whether the
#: feature was used (``None``: the case names none), and whether every harness check held.
#: A row differing from the expected one is a regression or a harness change to record.
OK: Final = (("SUCCESS",), None, True)
USED: Final = (("SUCCESS",), True, True)
CANCELLED: Final = (("CANCELLED", "SUCCESS"), None, True)
TRIPPED: Final = (("ERROR",), None, True)
GUARDED: Final = (("ERROR",), None, True)
EVERY_ARM: Final = {
    "hitl-approve": OK, "hitl-reject": OK, "hitl-edit": OK, "hitl-restart": OK,
    "hitl-cancel": CANCELLED, "hitl-ask": USED, "native-shell": USED,
    "layers-policy": OK, "layers-large": USED, "layers-output": OK, "layers-durable": OK,
}  # fmt: skip
NATIVE_APPROVAL: Final = {
    "hitl-native-approve": OK, "hitl-native-reject": OK, "hitl-native-edit": OK,
    "hitl-native-restart": OK,
}  # fmt: skip
EXPECTED: Final[dict[str, dict[str, tuple[Any, ...]]]] = {
    "react": EVERY_ARM,
    "react-deep": {**EVERY_ARM, "native-plan": USED, "native-subagent": USED,
                   "native-files": USED},
    "langgraph": {**EVERY_ARM, **NATIVE_APPROVAL, "native-plan": USED},
    "graph": {**EVERY_ARM, **NATIVE_APPROVAL, "native-plan": USED},
    "deepagents": {**EVERY_ARM, **NATIVE_APPROVAL, "native-plan": USED, "native-subagent": USED,
                   "native-files": USED},
    "openai": {**EVERY_ARM, "hitl-native-approve": OK, "hitl-native-reject": OK,
               "hitl-native-restart": OK, "native-handoff": USED, "native-agent-tool": USED,
               "hitl-guardrail": GUARDED},
}  # fmt: skip
#: The shell an arm's framework does not have: the harness's own (native-shell's gold calls are
#: Deep Agents' ``execute``, the scripted model's).
OWN_SHELL: Final = {"langgraph", "graph", "openai"}
CASES_AS_GIVEN: Final = cx.cases


def _not_offered(row: Mapping[str, Any]) -> bool:
    return bool(row.get("not_applicable")) and "not offered" in str(row["not_applicable"])


def compact(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """A case's row as the table above says it."""
    turns = row["turns"]
    used = [t["feature_used"] for t in turns if "feature_used" in t]
    held = all(c["ok"] for t in turns for c in t["checks"])
    scored = [t["score"]["correct"] for t in turns if t.get("score")]
    held = held and all(s is not False for s in scored)
    return tuple(t["status"] for t in turns), (any(used) if used else None), held


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))


async def _bench(out: Path, adapter: str, variant: str) -> dict[str, dict[str, Any]]:
    args = cx.arguments(
        ["--scripted", "--adapter", adapter, "--variant", variant, "--cases", ",".join(CASES),
         "--out", str(out), "--timeout", "120"]
    )  # fmt: skip
    await cx.bench(args, progress=lambda _: None)
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines()]
    return {x["case"]: x for x in rows}


# --------------------------------------------------------------------------- the cases
def test_the_categories_are_the_suites_and_each_case_names_its_arms() -> None:
    every = [c for c in cx.cases() if c.category in OURS]
    assert {c.category for c in every} == set(OURS) and set(OURS) <= set(cx.CATEGORIES)
    assert len({c.id for c in every}) == len(every)
    arms = set(native.ARMS.values())
    for case in every:
        assert set(case.adapters) <= arms, case.id
        if case.adapters and set(case.adapters) != arms:  # an arm left out is told why
            assert case.only_because.startswith("not offered"), case.id
    picked = cx.picked("native,hitl,hitl_end,layers", cx.cases())
    assert {c.id for c in picked} == {c.id for c in every}
    # the layer cases are every arm's
    assert all(set(c.adapters) in ({*()}, arms) for c in every if c.category == "layers")


#: The arms whose file tools write a virtual filesystem (absolute paths: ``/notes/stock.md``),
#: and those whose write a host folder (their working folder: a relative path stays in it).
VIRTUAL_FILES: Final = (("react", "deep"), ("deepagents", "main"))
HOST_FILES: Final = (("claude", "main"), ("kimi", "main"))
FILE_TOOLS: Final = (*native.FILES, "read_file", "Read")


def test_a_file_a_case_names_is_one_its_arms_write_without_leaving_their_folder() -> None:
    """A file a case asks for is written where its arm's file tool writes unasked: an absolute
    path on Deep Agents' virtual files; a relative one in a CLI's working folder, since a CLI's
    write outside it waits for a person's approval (what ``hitl-cli-approve`` asks on
    purpose: a turn that decides one) — never a pause nobody answers."""
    for case in (c for c in cx.cases() if c.category in OURS):
        virtual = any(cx.applies(case, *arm) for arm in VIRTUAL_FILES)
        host = any(cx.applies(case, *arm) for arm in HOST_FILES)
        for t in case.turns:
            paths = [str(args.get("file_path") or args.get("path"))
                     for rnd in t.calls for name, args in rnd if name in FILE_TOOLS]  # fmt: skip
            for path in paths:
                assert path in t.text, (case.id, path)
                assert not virtual or path.startswith("/"), (case.id, path)
                if host and t.decide is None:
                    assert not path.startswith(("/", "~")), (case.id, path)
                    assert ".." not in Path(path).parts, (case.id, path)


def test_plan_mode_is_a_case_only_where_the_model_can_enter_it() -> None:
    """Claude Code's model enters plan mode itself (``EnterPlanMode``); Kimi Code's (2.8.1) has
    no tool to: only its user turns it on, and its ``ExitPlanMode`` answers "Only the user can
    turn plan mode on" — so a prompt asking for plan mode is not its feature to use."""
    case = _case("native-plan-mode")
    assert cx.applies(case, "claude", "main") and not cx.applies(case, "kimi", "main")
    assert "Kimi" in case.only_because


def test_the_feature_detector_reads_calls_native_tools_and_answered_results() -> None:
    assert cx.feature_used(native.PLAN, [{"tool": "write_todos"}], ())
    assert cx.feature_used(native.SHELL, [], {"Bash"})
    assert not cx.feature_used(native.PLAN, [{"tool": "stock_level"}], {"read_file"})
    offered, answered = cx.tools_in([{
        "tools": [{"type": "function", "function": {"name": "write_todos"}}, "task"],
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "shell"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "2198"},
            {"role": "tool", "name": "write_todos",
             "content": "Error: write_todos is not a valid tool, try one of [ls]."},
        ],
    }])  # fmt: skip
    assert offered == {"write_todos", "task"} and answered == {"shell"}


@pytest.mark.parametrize("arm", sorted(LANGCHAIN_OPENAI))
async def test_every_case_runs_scripted_on_the_arm(
    arm: str, tmp_path: Path, offline: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each case on the arm, scripted with the feature used: its row as :data:`EXPECTED` says;
    every case the arm's framework does not offer is a ``not_applicable`` row saying so."""
    adapter, variant = LANGCHAIN_OPENAI[arm]
    native.RETIRED.clear()
    if arm in OWN_SHELL:
        shell = ((("sandbox_exec", {"command": "expr 314 \\* 7"}),),)
        monkeypatch.setattr(cx, "cases", lambda: _regolded("native-shell", shell))
    rows = await _bench(tmp_path / arm, adapter, variant)
    expected = EXPECTED[arm]
    got = {k: compact(v) for k, v in rows.items() if not v.get("not_applicable")}
    assert got == expected
    if "native-plan" in expected:  # langgraph: used by the tool node, yet never offered (N1)
        offered = rows["native-plan"]["turns"][0]["feature_offered"]
        assert offered is (arm != "langgraph")
    for case in cx.picked(",".join(CASES), cx.cases()):
        if case.id not in expected:
            assert _not_offered(rows[case.id]), (case.id, rows[case.id].get("not_applicable"))


def _regolded(cid: str, calls: tuple[Any, ...], answer: str | None = None) -> tuple[Any, ...]:
    """The suite's cases, ``cid``'s turns given ``calls`` as their gold calls (and ``answer``
    as the scripted model's reply)."""

    def turn(t: Any) -> Any:
        expect = t.expect if answer is None else dataclasses.replace(t.expect, reference=answer)
        return dataclasses.replace(t, calls=calls, expect=expect)

    return tuple(
        dataclasses.replace(c, turns=tuple(map(turn, c.turns))) if c.id == cid else c
        for c in CASES_AS_GIVEN()
    )


@pytest.mark.parametrize("arm", sorted(LANGCHAIN_OPENAI))
async def test_the_detector_stays_off_when_the_feature_is_not_used(arm: str, offline: None) -> None:
    """native-shell scripted with no call at all: the run answers, ``feature_used`` is off."""
    adapter, variant = LANGCHAIN_OPENAI[arm]
    case = next(c for c in _regolded("native-shell", ()) if c.id == "native-shell")
    row = await _in_process(case, adapter, variant)
    assert compact(row) == (("SUCCESS",), False, True)
    assert row["turns"][0]["feature_offered"] is True  # offered, not used


async def _in_process(case: Any, adapter: str, variant: str) -> dict[str, Any]:
    h = runner.harness()
    try:
        row, _ = await cx.run_case(
            h, case, model=cx.scripted_model(case), history="thread", window=None, max_steps=12,
            run_seconds=60, spend=cx.Spend(None, None), tag="proof", adapter=adapter,
            variant=variant,
        )  # fmt: skip
    finally:
        await h.aclose()
    return row


# --------------------------------------------------------------------------- the CLIs, scripted
#: Where a CLI's large result is kept (its working folder's ``.results``), as its result says.
CLI_SAVED: Final = r"also saved at (\S+?)\.\s"
RETIRE: Final = {"tool": "retire_sku", "args": {"sku": A}}
#: Each case's turns as the scripted Claude Code plays them (``FAKE_CLAUDE_KEYED``): Claude's
#: own tools as its built-ins, the harness's and the case's tools over its MCP server.
CLAUDE: Final[dict[str, list[list[dict[str, Any]]]]] = {
    "native-plan": [[
        {"builtin": "TodoWrite", "args": {"todos": [
            {"content": f"look up {A}", "status": "in_progress", "activeForm": "Looking up"}]}},
        {"tool": "stock_level", "args": {"sku": A}}, {"tool": "stock_level", "args": {"sku": B}},
        {"text": "1,279"}]],
    "native-subagent": [[
        {"agent": "general-purpose", "prompt": f"Look up the units on hand of {A}.",
         "steps": [{"tool": "stock_level", "args": {"sku": A}}, {"text": "314"}]},
        {"text": "314"}]],
    "native-files-cli": [[
        {"tool": "stock_level", "args": {"sku": A}},
        {"builtin": "Write", "args": {"file_path": "notes/stock.md", "content": f"{A}: 314"}},
        {"builtin": "Read", "args": {"file_path": "notes/stock.md"}}, {"text": "314"}]],
    "native-shell": [[{"builtin": "Bash", "args": {"command": "expr 314 \\* 7"}},
                      {"text": "2,198"}]],
    "native-plan-mode": [[
        {"builtin": "ExitPlanMode", "args": {"plan": f"Look up {A}."}},
        {"tool": "stock_level", "args": {"sku": A}}, {"text": "314"}]],
    "hitl-approve": [[RETIRE, {"text": f"Retired {A}."}]],
    "hitl-reject": [[RETIRE, {"text": f"The retirement of {A} was rejected: nothing changed."}]],
    "hitl-edit": [[RETIRE, {"text": f"Retired {B}."}]],
    "hitl-cancel": [[RETIRE, {"text": f"Retired {A}."}], [{"text": "Yes: nothing was retired."}]],
    "hitl-restart": [[RETIRE, {"text": f"Retired {A}."}]],
    "hitl-ask": [[  # the agent's declared ask_user: the one ask, on every arm
        {"tool": "ask_user", "args": {"question": "Which region do you mean?",
                                      "options": ["north", "south", "east", "west"]}},
        {"tool": "stock_level", "args": {"sku": A, "region": "north"}}, {"text": "28"}]],
    "hitl-cli-approve": [[
        {"builtin": "Write", "args": {"file_path": "../handoff/note.txt", "content": "ready"}},
        {"text": "Done: note.txt holds ready."}]],
    "layers-policy": [[{"tool": "supplier_portal", "args": {"supplier": "SUP-04"}},
                       {"text": "The supplier portal is refused by this deployment's policy."}]],
    "layers-large": [[
        {"tool": "sales_rows", "args": {"store": "S14", "start": "2026-09-01",
                                        "end": "2026-09-30"}},
        {"tool": "query_result", "told": CLI_SAVED,
         "args": {"file_path": "{told}", "sql": "SELECT COUNT(*) FROM result WHERE units > 3"}},
        {"text": "{last}"}]],
    "layers-output": [[
        {"tool": "stock_level", "args": {"sku": A}}, {"tool": "stock_level", "args": {"sku": B}},
        {"builtin": "Bash", "args": {"command": f"printf '{A},314\\n{B},965\\n' > outputs/stock.csv"}},
        {"text": "Saved stock.csv for you."}]],
    "layers-durable": [[{"tool": "warehouse_count", "args": {"sku": A}}, {"text": "314"}]],
}  # fmt: skip


def _case(cid: str) -> Any:
    return next(c for c in cx.cases() if c.id == cid)


async def _cli_case(
    case: Any, adapter: str, adapt: Callable[[Any], Any], monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    h = runner.harness()
    try:
        row, _ = await cx.run_case(
            h, case, model=cx.scripted_model(case, keyed=True), history="thread", window=None,
            max_steps=12, run_seconds=60, spend=cx.Spend(None, None), tag="proof",
            adapter=adapter, adapt=adapt,
        )  # fmt: skip
    finally:
        await h.aclose()
    return row


def _claude(tmp: Path, case: Any, script: list[list[dict[str, Any]]]) -> Callable[[Any], Any]:
    from benchmark.cost import freeconv as fc

    keyed = tmp / "keyed.json"
    keyed.write_text(json.dumps([[t.text, s] for t, s in zip(case.turns, script, strict=True)]))
    return fc.fake_claude(keyed, tmp / "sessions")


def _kimi(tmp: Path, script: list[dict[str, Any]]) -> Callable[[Any], Any]:
    def adapt(agent: Any) -> Any:
        env = {**agent.env, "FAKE_ACP_SCRIPT": json.dumps(script),
               "FAKE_ACP_RECORD": str(tmp / "record.json")}  # fmt: skip
        out = dataclasses.replace(agent, command=(sys.executable, FAKE_ACP), env=env)
        # the case's tools ride on the agent, not in a field: a copy keeps them
        object.__setattr__(out, TOOLS_ATTRIBUTE, getattr(agent, TOOLS_ATTRIBUTE))
        return out

    return adapt


#: Each case's (one-turn) script as the scripted ACP agent plays Kimi Code (``FAKE_ACP_SCRIPT``):
#: Kimi's own tools as its built-ins, the harness's and the case's over its MCP server.
KIMI: Final[dict[str, list[dict[str, Any]]]] = {
    "native-plan": [
        {"builtin": "TodoList", "args": {"todos": [{"title": f"look up {A}", "status": "pending"}]}},
        {"tool": "stock_level", "args": {"sku": A}}, {"tool": "stock_level", "args": {"sku": B}},
        {"text": "1,279"}],
    "native-subagent": [
        {"agent": {"description": "look up", "prompt": f"Look up the units on hand of {A}.",
                   "subagent_type": "coder"}, "result": "314"},
        {"text": "314"}],
    "native-files-cli": [
        {"tool": "stock_level", "args": {"sku": A}},
        {"builtin": "Write", "args": {"path": "notes/stock.md", "content": f"{A}: 314"}},
        {"builtin": "Read", "args": {"path": "notes/stock.md"}, "output": f"{A}: 314"},
        {"text": "314"}],
    "native-shell": [{"builtin": "Bash", "args": {"command": "expr 314 \\* 7"}, "output": "2198"},
                     {"text": "2,198"}],
    "hitl-approve": [RETIRE, {"text": f"Retired {A}."}],
    "hitl-reject": [RETIRE, {"text": f"The retirement of {A} was rejected: nothing changed."}],
    "hitl-edit": [RETIRE, {"text": f"Retired {B}."}],
    "hitl-restart": [RETIRE, {"text": f"Retired {A}."}],
    "hitl-cancel": [RETIRE, {"text": "Yes: nothing was retired."}],
    "hitl-ask": [  # the agent's declared ask_user: the one ask, on every arm
        {"tool": "ask_user", "args": {"question": "Which region do you mean?",
                                      "options": ["north", "south", "east", "west"]}},
        {"tool": "stock_level", "args": {"sku": A, "region": "north"}}, {"text": "28"}],
    "hitl-cli-approve": [
        {"builtin": "Write", "args": {"path": "../handoff/note.txt", "content": "ready"},
         "ask": True, "output": ""},
        {"text": "Done: note.txt holds ready."}],
    "layers-policy": [{"tool": "supplier_portal", "args": {"supplier": "SUP-04"}},
                      {"text": "The supplier portal is refused by this deployment's policy."}],
    "layers-large": [
        {"tool": "sales_rows", "args": {"store": "S14", "start": "2026-09-01",
                                        "end": "2026-09-30"}},
        {"tool": "query_result", "told": CLI_SAVED,
         "args": {"file_path": "{told}", "sql": "SELECT COUNT(*) FROM result WHERE units > 3"}},
        {"text": "{last}"}],
    "layers-output": [
        {"tool": "stock_level", "args": {"sku": A}}, {"tool": "stock_level", "args": {"sku": B}},
        {"builtin": "Bash", "run": True,
         "args": {"command": f"printf '{A},314\\n{B},965\\n' > outputs/stock.csv"}},
        {"text": "Saved stock.csv for you."}],
    "layers-durable": [{"tool": "warehouse_count", "args": {"sku": A}}, {"text": "314"}],
}  # fmt: skip


def _cli_expected(cid: str) -> tuple[Any, ...]:
    case = _case(cid)
    if cid == "hitl-cancel":
        return CANCELLED
    return USED if any(t.uses for t in case.turns) else OK


@pytest.fixture
def cli_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: None) -> Path:
    monkeypatch.setenv("CLAUDE_RUN_ROOT", str(tmp_path / "claude"))
    monkeypatch.setenv("KIMI_RUN_ROOT", str(tmp_path / "kimi"))
    native.RETIRED.clear()
    return tmp_path


@pytest.mark.parametrize("cid", sorted(CLAUDE))
async def test_every_case_runs_on_the_scripted_claude_code(
    cid: str, cli_roots: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(cid)
    row = await _cli_case(case, "claude", _claude(cli_roots, case, CLAUDE[cid]), monkeypatch)
    assert compact(row) == _cli_expected(cid)


@pytest.mark.parametrize("cid", sorted(set(KIMI) - {"hitl-cancel"}))
async def test_every_case_runs_on_the_scripted_kimi_code(
    cid: str, cli_roots: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = await _cli_case(_case(cid), "kimi", _kimi(cli_roots, KIMI[cid]), monkeypatch)
    assert compact(row) == _cli_expected(cid)


async def test_kimi_cancelled_while_waiting_starts_its_next_turn_in_a_new_session(
    cli_roots: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hitl-cancel on Kimi: cancelled while the approval waits; the next turn is a new ACP
    session told the run was cancelled (the scripted agent then starts its script again, so
    the second turn's end is not this proof's)."""
    row = await _cli_case(
        _case("hitl-cancel"), "kimi", _kimi(cli_roots, KIMI["hitl-cancel"]), monkeypatch
    )
    # the second turn: the scripted agent, in its new session, starts its script again and
    # pauses on the same call (real Kimi reads that the run was cancelled)
    assert [t["status"] for t in row["turns"]] == ["CANCELLED", "PAUSED"]
    record = json.loads((cli_roots / "record.json").read_text())
    assert [s["how"] for s in record["sessions"]] == ["new", "new"]
    assert "cancelled before it answered" in record["prompts"][1]


@pytest.mark.parametrize("cli", ["claude", "kimi"])
async def test_the_detector_stays_off_on_a_cli_that_did_not_use_it(
    cli: str, cli_roots: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case("native-shell")
    said = {"text": "2,198"}
    adapt = _claude(cli_roots, case, [[said]]) if cli == "claude" else _kimi(cli_roots, [said])
    row = await _cli_case(case, cli, adapt, monkeypatch)
    assert compact(row) == (("SUCCESS",), False, True)


def test_every_cli_case_is_scripted() -> None:
    for cli, scripts in (("claude", CLAUDE), ("kimi", KIMI)):
        ours = [c for c in cx.cases() if c.category in OURS]
        meant = {c.id for c in ours if not c.adapters or native.ARMS[cli] in c.adapters}
        assert meant == set(scripts), cli


# --------------------------------------------------------------------------- the inventory
DOC: Final = Path(__file__).resolve().parents[2] / "docs" / "research" / "native-features.md"


def test_every_item_of_every_surface_is_mapped() -> None:
    inv = native_surface.inventory()
    assert set(inv) == set(native_surface.ARMS)
    unmapped = [(f, i) for f, rows in inv.items() for i, r in rows if r.pattern == ".*" and
                r.ref == "no rule names it"]  # fmt: skip
    assert not unmapped
    assert all(r.bucket in native_surface.BUCKETS for rows in inv.values() for _, r in rows)
    # the surfaces are the installed packages': none shrank to nothing
    assert all(len(rows) >= 10 for rows in inv.values())


FEATURE_ID: Final = re.compile(r"\bF\d+[a-z]*\b")
CASE_ID: Final = re.compile(r"\b(?:native|hitl|layers)-[a-z-]*[a-z]\b")


def test_every_matrix_cell_and_case_the_inventory_cites_exists() -> None:
    from tests.matrix.generate import RUNNABLE

    features = {c.id.split("-")[0] for c in RUNNABLE}
    ids = {c.id for c in cx.cases() if c.category in OURS}
    refs = [r.ref for rules in native_surface.RULES.values() for r in rules]
    refs += [f"{x.ref} {x.why}" for x in native_surface.LAYERS]
    refs += [v for _, cells in native_surface.SUMMARY for v in cells.values()]
    cited = {m for ref in refs for m in FEATURE_ID.findall(ref)}
    assert cited and cited <= features, cited - features
    named = {m for ref in refs for m in CASE_ID.findall(ref)}
    assert named and named <= ids, named - ids
    for item in native_surface.LAYERS:
        if item.bucket == "matrix":
            assert native_surface._m(item.ref), item.item


CITED_PATH: Final = re.compile(r"\b(?:tests|benchmark|docs)/[\w/.-]+\.(?:py|md)\b")
SIBLING: Final = re.compile(r"(?<=, )(test_\w+\.py)\b")


def test_every_file_the_inventory_cites_exists() -> None:
    root = Path(__file__).resolve().parents[2]
    page = native_surface.render()
    cited = set(CITED_PATH.findall(page))
    assert cited and all((root / c).is_file() for c in cited), [
        c for c in cited if not (root / c).is_file()
    ]
    for name in SIBLING.findall(page):  # "tests/integration/a.py, b.py": b.py beside a.py
        assert any(p.name == name for p in (root / "tests").rglob(name)), name
    for source in re.findall(r"\b((?:adapters/)?\w+\.py):(\d+)", page):
        path = root / "src" / "trellis" / "harness" / source[0]
        assert path.is_file() and int(source[1]) <= len(path.read_text().splitlines()), source


def test_the_page_is_the_inventory() -> None:
    """``docs/research/native-features.md`` is what ``python -m benchmark.cost.native_surface``
    prints: a surface that changed (a new SDK) or a rule changes it."""
    assert DOC.read_text() == native_surface.render()
