"""The free-conversation set (``benchmark/cost/freeconv.py``) without a model: its seeded worlds,
its blinding (nothing an agent reads carries a forbidden word or an expected value), the
simulator hook and the scripted Claude CLI's keyed turns."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from benchmark.cost import freeconv as fc
from benchmark.cost import freeconv_rules as fr
from trellis.harness import history

TODAY = "2026-11-29"
WORDS = re.compile(rf"({'|'.join(fc.FORBIDDEN)})", re.IGNORECASE)


def test_the_worlds_are_fixed_by_the_seed_and_their_codes_unique() -> None:
    assert fc.chat_world() == fc.chat_world(fc.SEED)
    w, f = fc.chat_world(), fc.flow_world()
    codes = [*w.codes(), *f.codes()]
    assert len(codes) == len(set(codes))
    assert w.quote_old != w.quote_new and w.po_old != w.po_new


def test_every_need_is_driven_once_or_more_by_the_chat() -> None:
    steps = fc.chat_steps(fc.chat_world(), "react", TODAY)
    driven = {s.need for s in steps if s.need}
    assert driven == {n for n in fr.NEEDS if not n.startswith(("wf-", "job-", "pf-", "bg-"))}
    # each keyed message is said once: a scripted model answers a message by its words
    texts = [s.text for s in steps]
    assert len(texts) == len(set(texts))
    assert not any(a != b and a in b for a in texts for b in texts)


def test_a_turn_asked_about_is_the_one_it_names() -> None:
    steps = fc.chat_steps(fc.chat_world(), "react", TODAY)
    for s in steps:
        if s.expect is not None and s.expect.of_turn is not None:
            asked = steps[s.expect.of_turn]
            assert asked.thread == s.thread
            if s.expect.tool:
                assert any(n == s.expect.tool for rnd in asked.calls for n, _ in rnd)


def test_nothing_an_agent_reads_carries_a_forbidden_word() -> None:
    readable = [fc.SYSTEM, fc.PROJECT]
    for t in (*fc.CHAT_TOOLS, *fc.FLOW_TOOLS, *fc.LONG_FLOW_TOOLS):
        readable += [t.spec.name, t.spec.description, json.dumps(t.spec.input_schema)]
    for folder, named in fc.skill_texts().items():
        readable += [folder, *named, *named.values()]
    steps = fc.chat_steps(fc.chat_world(), "react", TODAY)
    readable += [s.text for s in steps] + [
        s.text for s in fc.flow_steps(fc.flow_world(), "react").values()
    ]
    found = [text for text in readable if WORDS.search(text)]
    assert not found


def test_no_expected_value_is_in_a_skill_or_a_tool_description() -> None:
    values = fc.expected_values(fc.chat_world(), fc.flow_world())
    texts = [t.spec.description for t in (*fc.CHAT_TOOLS, *fc.FLOW_TOOLS, *fc.LONG_FLOW_TOOLS)]
    texts += [text for named in fc.skill_texts().values() for text in named.values()]
    assert not [v for v in values for text in texts if v in text]


def test_a_cells_folder_is_listed_with_what_it_must_not_hold(tmp_path: Path) -> None:
    root = fc.cell_root(tmp_path, 3)
    assert root.name == fc.PROJECT and "react" not in str(root)
    (root / "cwd").mkdir(parents=True)
    (root / "cwd" / "AGENTS.md").write_text("a note")
    assert fc.listed(root, {"HB-1234"})["found"] == []
    (root / "cwd" / "leak.txt").write_text("HB-1234 for the benchmark")
    found = fc.listed(root, {"HB-1234"})["found"]
    assert any("HB-1234" in f for f in found) and any("benchmark" in f for f in found)


def test_the_simulator_rewords_only_through_its_hook_and_keeps_the_values() -> None:
    step = fc.chat_steps(fc.chat_world(), "react", TODAY)[4]
    assert fc.Simulator().said(step, 4) == (step.text, None)  # the dry run: fixed phrasing
    asked: list[str] = []

    def reword(prompt: str) -> str:
        asked.append(prompt)
        return f"hey how many {step.mentions[0]} r left"

    text, style = fc.Simulator(reword=reword).said(step, 4)
    assert text.startswith("hey") and style in fc.STYLES
    assert step.need is not None and step.need in asked[0] and step.mentions[0] in asked[0]
    assert "stock_level" not in asked[0]  # never the expected source
    dropped = fc.Simulator(reword=lambda _: "how much stock?").said(step, 4)
    assert dropped == (step.text, None)  # a value dropped: the fixed phrasing is sent


def test_the_scripted_claude_cli_plays_the_turn_its_prompt_names(tmp_path: Path) -> None:
    script = [("How many units?", [[("stock_level", {"sku": "S"})], "1 unit"])]
    keyed = fc.claude_script(script)
    assert keyed == [
        ["How many units?", [{"tool": "stock_level", "args": {"sku": "S"}}, {"text": "1 unit"}]]
    ]
    assert fc.claude_script([("x", [[("Skill", {"skill": "a"})], "ok"])])[0][1][0] == {
        "builtin": "Skill", "args": {"skill": "a"},
    }  # fmt: skip
    # the background stage's status from Claude Code's own task list: its own tool, never a
    # call of the harness's server
    (status,) = fc.own_bg_steps(fc.flow_world(), "claude")["status"].calls
    played = fc.claude_script([("How?", [status, "fine"])])[0][1][0]
    assert played == {"builtin": "ReadNotifications", "args": {}}


def test_asked_for_the_previous_workflow_with_memory_off_the_script_reads_the_runs() -> None:
    # list_runs is offered memory on or off, and the scorer judges these turns from the store
    # with memory off: the scripted model reads it there, and answers from memory with it on
    steps = fc.flow_steps(fc.flow_world(), "react")
    asked = {steps[n].text for n in ("previous", "previous-new")}
    for memory, first in ((False, ["list_runs"]), (True, [])):
        script = dict(fc.keyed_script(list(steps.values()), memory))
        for text in asked:
            *rounds, reply = script[text]
            assert [name for rnd in rounds for name, _ in rnd] == first
            assert "margin-report" in reply


def test_the_pilot_draws_three_workflow_cells_by_the_seed() -> None:
    adapters = ("react", "langgraph", "graph", "deepagents", "openai", "claude", "kimi")
    cells = fc.cells_of(adapters, ("on", "off"))
    assert len(cells) == 14
    drawn = fc.pilot_flow_cells(cells)
    assert len(drawn) == 3 and drawn == fc.pilot_flow_cells(cells)


def test_what_memory_attached_is_split_and_marked_by_the_values_the_turn_needs() -> None:
    context = (
        "<memory_context>\nWhat memory holds for this message:\n\n## Memories\n"
        "- The Harbor access code is HB-1234.\n- Odessa prefers mornings.\n</memory_context>"
    )
    found = fc.attached(context, ("HB-1234",))
    assert found["attached_items"] == 2 and found["useful_items"] == 1
    assert 0 < found["useful_share"] < 1
    assert fc.attached(None, ("HB-1234",))["useful_share"] is None


@pytest.mark.parametrize("memory", [True, False])
def test_the_lines_a_context_is_marked_off_with_are_no_items(memory: bool) -> None:
    """A context marked off, memory on or off (``history.marked``): its tags and lead-in frame
    it, as its headings do; only its lines are items."""
    context = history.marked("## This conversation\n1. HB-1234 asked\n- Odessa", memory=memory)
    found = fc.attached(context, ("HB-1234",))
    assert found["attached_items"] == 2 and found["useful_items"] == 1


def test_the_preload_is_fixed_and_holds_no_value_of_the_world() -> None:
    chats = fc.preload_statements()
    assert sum(len(c) for c in chats) == fc.PRELOAD and chats == fc.preload_statements()
    values = fc.expected_values(fc.chat_world(), fc.flow_world())
    assert not [v for c in chats for line in c for v in values if v in line]


def test_the_long_chat_asks_after_turn_60_for_values_of_its_first_ten() -> None:
    steps = fc.long_steps(fc.chat_world(), "react")
    assert len(steps) == fc.LONG_TURNS
    late = [s for s in steps[fc.LONG_ASKED :] if s.expect is not None]
    assert len(late) == fc.LONG_TURNS - fc.LONG_ASKED
    early = " ".join(s.text for s in steps[:10])
    assert all(s.mentions[0] in early for s in late)
    texts = [s.text for s in steps]
    assert not any(a != b and a in b for a in texts for b in texts)


def test_the_owners_report_tells_states_tools_and_what_is_missing() -> None:
    rows = [
        {"cell": "react/memory-on", "conversation": "chat", "need": "tool-now", "verdict": True,
         "reason": "has every value", "calls": [{"tool": "stock_level", "status": "ok"}], "native": []},
        {"cell": "react/memory-off", "conversation": "chat", "need": "tool-now", "verdict": False,
         "reason": "stock_level not called", "calls": [{"tool": "memory_search", "status": "ok"}], "native": []},
        {"cell": "kimi/memory-on", "conversation": "chat", "need": "correction", "verdict": True,
         "reason": "passed, ['PO-1'] also named: read by hand", "calls": [], "native": ["Skill"]},
        {"cell": "react/memory-on", "conversation": "platform", "need": "pf-page", "verdict": None,
         "reason": "not supported: no web-page tool", "calls": [], "native": []},
    ]  # fmt: skip
    cells = [
        {"cell": "react/memory-on", "offered": {"chat": ["stock_level", "memory_search"]}},
        {"cell": "react/memory-off", "offered": {"chat": ["stock_level"]}},
        {"cell": "kimi/memory-on", "offered": {"chat": ["mcp__trellis__stock_level", "Skill"]}},
    ]
    found = fc.owner_report(rows, cells)
    chat = found["tables"]["chat"]
    assert chat["tool-now"]["react/memory-on"]["state"] == "works"
    assert chat["tool-now"]["react/memory-on"]["used"] == {"app": ["stock_level"]}
    assert chat["tool-now"]["react/memory-off"]["used"] == {"harness:memory": ["memory_search"]}
    assert chat["correction"]["kimi/memory-on"]["state"] == "works, read by hand"
    assert found["tables"]["platform"]["pf-page"]["react/memory-on"]["state"] == "not supported"
    assert {"family": "chat", "need": "tool-now", "cell": "react/memory-off",
            "line": "offered, not called", "tools": ["stock_level"]} in found["missing"]  # fmt: skip
    assert "memory_search" in found["unanswerable"]["react/memory-on"]["earlier chats or runs"]
    assert found["unanswerable"]["react/memory-off"]["earlier chats or runs"].startswith("no tool")
    assert "| tool-now |" in fc.owner_markdown(found)


def _verdicts(out: Path) -> dict[tuple[str, str, int], object]:
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines() if x.strip()]
    return {
        (r["cell"], r["conversation"], r["turn"]): r.get("verdict") for r in rows if "turn" in r
    }


@pytest.mark.timeout(600)
def test_each_cells_verdicts_are_the_same_run_alone_and_side_by_side(tmp_path: Path) -> None:
    """Cells are processes of their own: run one after another and side by side, every
    turn's verdict is the same (memory off, the chat, the scripted model: no service)."""
    import os
    import subprocess
    import sys

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLM_", "MEMORY_", "ANTHROPIC_", "OPENAI_", "RUNS_URL"))
    }
    env["TMPDIR"] = str(tmp_path)
    found = {}
    for n in (1, 2):
        out = tmp_path / f"run{n}"
        argv = [sys.executable, "-m", "benchmark.cost.freeconv", "--scripted", "--chat-only",
                "--memory", "off", "--adapters", "react,react-deep", "--parallel", str(n),
                "--root", str(tmp_path / f"root{n}"), "--private", str(tmp_path / f"private{n}"),
                "--out", str(out)]  # fmt: skip
        subprocess.run(argv, env=env, check=True, capture_output=True, timeout=540)
        found[n] = _verdicts(out)
    assert found[1] and found[1] == found[2]
    assert all(v is not False for v in found[1].values())
    report = json.loads((tmp_path / "run2").with_suffix(".json").read_text())
    assert [p["exit"] for p in report["processes"]] == [0, 0]


@pytest.mark.timeout(600)
def test_a_scripted_claude_cell_plays_its_turns_on_the_scripted_cli(tmp_path: Path) -> None:
    """The scripted Claude cell runs on the repo's scripted Claude CLI (no real CLI, no model):
    it is not refused for want of a model's name, every chat turn has a verdict and none fails,
    and the scripted CLI noted what it was started with."""
    import os
    import subprocess
    import sys

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLM_", "MEMORY_", "ANTHROPIC_", "OPENAI_", "RUNS_URL"))
    }
    env["TMPDIR"] = str(tmp_path)
    out, private = tmp_path / "out", tmp_path / "private"
    argv = [sys.executable, "-m", "benchmark.cost.freeconv", "--scripted", "--chat-only",
            "--memory", "off", "--adapters", "claude", "--parallel", "1",
            "--root", str(tmp_path / "root"), "--private", str(private), "--out", str(out)]  # fmt: skip
    subprocess.run(argv, env=env, check=True, capture_output=True, timeout=540)
    report = json.loads(out.with_suffix(".json").read_text())
    assert [p["exit"] for p in report["processes"]] == [0]
    verdicts = _verdicts(out)
    assert verdicts and all(v is not False for v in verdicts.values()), verdicts
    assert list(private.glob("*/sessions/record.json"))  # the scripted CLI ran


def test_each_cell_gets_its_own_job_on_the_proxy_and_its_share_of_the_cap() -> None:
    assert fc.job_url("http://127.0.0.1:18999/x/v1", "fc-03") == "http://127.0.0.1:18999/fc-03/v1"
    assert fc.job_of("http://127.0.0.1:18999/fc-pre/v1") == "fc-pre"
    assert fc.job_of("https://api.anthropic.com/v1") == ""  # a provider's own URL: no job
    import argparse

    args = argparse.Namespace(**dict.fromkeys(fc.PASSED), **dict.fromkeys(fc.SWITCHES, False),
                              messages=None)  # fmt: skip
    argv = fc.cell_argv(args, "react", "on", 2, Path("o"), Path("p"), True, share=0.25)
    assert argv[argv.index("--max-usd") + 1] == "0.250000"
    assert "--only" in argv and argv[argv.index("--only") + 1] == "react:on"


def test_one_cell_runs_on_the_store_loaded_before_and_the_others_load_nothing() -> None:
    import argparse

    def launcher(**given: object) -> argparse.Namespace:
        return argparse.Namespace(**{**dict.fromkeys(fc.PASSED), **dict.fromkeys(fc.SWITCHES, False),
                                     "messages": None, "preloaded": None, "preload": False, **given})  # fmt: skip

    args = launcher()
    args.preloaded = "react:on=932685"
    keys = {"FREECONV_KEY_01": "k1", "FREECONV_KEY_02": "k2", "FREECONV_KEY_03": "k3"}
    mine = fc.cell_argv(args, "react", "on", 0, Path("o"), Path("p"), True)
    assert mine[mine.index("--tag") + 1] == "932685" and "--no-preload" in mine
    assert fc.cell_key(args, "react", "on", 0, keys) is None  # the launcher's own tenant
    other = fc.cell_argv(args, "kimi", "on", 2, Path("o"), Path("p"), True)
    assert "--no-preload" in other and "--tag" not in other
    assert fc.cell_key(args, "kimi", "on", 2, keys) == "k3"
    off = fc.cell_argv(args, "react", "off", 1, Path("o"), Path("p"), True)
    assert "--no-preload" not in off and "--tag" not in off
    args.preload = True  # the owner's switch: the other memory-on cells load the statements
    assert "--no-preload" not in fc.cell_argv(args, "kimi", "on", 2, Path("o"), Path("p"), True)
    with pytest.raises(ValueError):
        fc.preloaded_cell("react:off=932685")


def test_a_cells_memory_at_the_start_is_named_in_the_report() -> None:
    import argparse

    def cell(**given: object) -> argparse.Namespace:
        return argparse.Namespace(**{"tag": None, "no_preload": False, **given})

    assert fc.preload_of(False, cell()) is None
    assert fc.preload_of(True, cell()) == f"loaded here ({fc.PRELOAD} statements)"
    assert fc.preload_of(True, cell(no_preload=True)) == "none"
    assert (
        fc.preload_of(True, cell(tag="932685", no_preload=True)) == "preloaded before, tag 932685"
    )


@pytest.mark.timeout(600)
def test_a_cell_given_a_tag_runs_on_that_users_store_and_loads_nothing(tmp_path: Path) -> None:
    """Scripted, against the private memory stack (skipped without it): a store loaded under a
    tag, then a cell's process given that tag with no preload: the chat's user and agent are
    that tag's, no statement is written again, and memory attaches what the store held."""
    import os
    import subprocess
    import sys

    if not os.environ.get("MEMORY_URL") or not os.environ.get("TRELLIS_API_KEY"):
        pytest.skip("no memory service: MEMORY_URL and TRELLIS_API_KEY")
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "ANTHROPIC_", "OPENAI_"))
    }
    env["TMPDIR"] = str(tmp_path)
    common = [
        "--scripted",
        "--root",
        str(tmp_path / "root"),
        "--private",
        str(tmp_path / "private"),
    ]
    tag = os.urandom(3).hex()
    pre = tmp_path / "pre"
    subprocess.run([sys.executable, "-m", "benchmark.cost.freeconv", *common, "--only", "react:on",
                    "--preload-only", "--tag", tag, "--preload-wait", "120", "--out", str(pre)],
                   env=env, check=True, capture_output=True, timeout=540)  # fmt: skip
    loaded = json.loads(pre.with_suffix(".json").read_text())
    assert loaded["user"] == f"maya-{tag}-desk-chat" and loaded["memories"] > 0
    out = tmp_path / "cell"
    subprocess.run([sys.executable, "-m", "benchmark.cost.freeconv", *common, "--only", "react:on",
                    "--chat-only", "--pilot", "--tag", tag, "--no-preload", "--out", str(out)],
                   env=env, check=True, capture_output=True, timeout=540)  # fmt: skip
    report = json.loads(out.with_suffix(".json").read_text())
    (cell,) = report["cells"]
    assert cell["tag"] == tag and cell["preload"] == f"preloaded before, tag {tag}"
    rows = [json.loads(x) for x in out.with_suffix(".jsonl").read_text().splitlines() if x.strip()]
    assert rows and all(r.get("verdict") is not False for r in rows if "turn" in r)
    assert rows[0]["turn"] == 0 and rows[0]["attached_items"] > 0  # the first turn: the old store
    # a second run on the same tag: the same store, conversations of its own (its first
    # message is the first of its chat)
    again = tmp_path / "again"
    subprocess.run([sys.executable, "-m", "benchmark.cost.freeconv", "--scripted", "--root",
                    str(tmp_path / "root2"), "--private", str(tmp_path / "private2"), "--only",
                    "react:on", "--chat-only", "--pilot", "--tag", tag, "--no-preload", "--out",
                    str(again)], env=env, check=True, capture_output=True, timeout=540)  # fmt: skip
    first = json.loads((tmp_path / "private2" / "requests" / "react-memory-on.chat.jsonl")
                       .read_text().splitlines()[0])  # fmt: skip
    said = [m for m in first["messages"] if m.get("role") == "user"]
    assert len(said) == 1


def test_each_stage_runs_alone_by_its_own_flag() -> None:
    import argparse

    def run(*flags: str) -> list[str]:
        given = dict.fromkeys([*fc.ONLY, "long_chat"], False) | dict.fromkeys(flags, True)
        return fc.stages_of(argparse.Namespace(**given))

    assert run() == ["chat", "platform", "background", "long-flow", "flows"]
    assert run("long_chat") == [s for s in fc.STAGES if s != "schedules"]
    assert run("schedules_only") == ["schedules"]
    assert run("chat_only") == ["chat"]
    assert run("flows_only") == ["flows"] and run("background_only") == ["background"]
    assert run("platform_only") == ["platform"] and run("long_only") == ["long"]
    assert run("chat_only", "long_chat") == ["chat", "long"]
    assert run("flows_only", "background_only") == ["background", "flows"]


def test_a_claude_cells_cli_reaches_its_model_only_through_its_proxy_job(tmp_path: Path) -> None:
    route = fc.claude_route("http://127.0.0.1:18999/fc-10/v1", "claude-haiku-5-5", tmp_path / "cfg")
    assert route["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18999/fc-10"
    assert route["ANTHROPIC_API_KEY"] == "dummy" and route["CLAUDE_CONFIG_DIR"] == str(
        tmp_path / "cfg"
    )
    assert {route[k] for k in route if k.endswith("_MODEL")} == {"claude-haiku-5-5"}
    environ = {"CLAUDE_CODE_OAUTH_TOKEN": "login", "ANTHROPIC_AUTH_TOKEN": "t", "HOME": "/root"}
    fc.routed(environ, route)
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in environ and "ANTHROPIC_AUTH_TOKEN" not in environ
    assert environ["ANTHROPIC_BASE_URL"].endswith("/fc-10") and environ["HOME"] == "/root"
    # no proxy: an empty base, or a provider's own (``/v1`` is no job): the cell does not run
    for base in ("", "https://api.anthropic.com/v1"):
        with pytest.raises(RuntimeError, match="did not run"):
            fc.claude_route(base, "claude-haiku-5-5", tmp_path / "cfg")


def test_a_claude_cells_model_is_the_one_given_never_a_hidden_default() -> None:
    given = argparse.Namespace(model="some-model", scripted=False)
    assert fc.claude_model(given) == "some-model"
    assert fc.claude_model(argparse.Namespace(model=None, scripted=True)) == "scripted"
    with pytest.raises(RuntimeError, match="--model"):
        fc.claude_model(argparse.Namespace(model=None, scripted=False))


def test_a_stage_an_sdk_session_cell_does_not_run_is_said_and_counted(tmp_path: Path) -> None:
    cell = fc.Cell("openai", False, 6, tmp_path, mode="off", variant="session")
    rows = fc.stages_not_run(cell, ["chat", "platform", "flows"], flows_here=True)
    assert [r["conversation"] for r in rows] == ["platform", "flows"]
    assert all(r["verdict"] is None and "openai-session/memory-off" in r["line"] for r in rows)
    assert all("chats only" in r["reason"] for r in rows)
    assert fc.summary(rows)["stages_not_run"] == 2


def test_a_stage_a_cell_outside_the_workflow_cells_does_not_run_is_said(tmp_path: Path) -> None:
    cell = fc.Cell("react", True, 0, tmp_path, mode="on")
    stages = ["chat", "long", "platform", "background", "long-flow", "flows"]
    rows = fc.stages_not_run(cell, stages, flows_here=False)
    assert [r["conversation"] for r in rows] == ["platform", "background", "long-flow", "flows"]
    assert all("workflow cells" in r["reason"] and "react/memory-on" in r["line"] for r in rows)
    assert fc.stages_not_run(cell, stages, flows_here=True) == []
    assert fc.summary(rows)["stages_not_run"] == 4


def test_a_turn_the_set_does_not_judge_is_written_with_no_verdict() -> None:
    hand = fr.Verdict(False, "not judged by the set: names a removed schedule", judged=False)
    got = fc._verdict_of({"status": "SUCCESS"}, hand)
    assert got == {"verdict": None, "reason": hand.why}


def test_the_workflow_turns_are_told_the_run_stores_facts() -> None:
    """The workflows by the forms an answer names them, in the order they were started, and
    how the store says each stands (list_runs' words)."""
    w = fc.flow_world()
    runs = fc.run_names(w)
    assert [forms[0] for forms in runs] == [f.skill for f in w.flows]
    assert w.order in runs[0] and w.sku in runs[1]
    assert fr.store_said(["SUCCESS", "RUNNING", "PAUSED"]) == (
        ("done", "finished"),
        ("running",),
        ("waiting",),
    )


def test_a_status_turn_names_the_runs_open_before_and_after_it_either_way_the_others() -> None:
    """A "What is running?" turn is judged by the runs open when it was asked and still open once
    it was answered: a run that ended while the model worked may be named either way or not at
    all, as the model's own call may have read it before or after it ended."""
    running, done = "RUNNING", "SUCCESS"
    picked, ended = fr.open_through([running, done, running], [done, done, running])
    assert picked == (2,)
    assert ended == (("running", "done", "finished"), ("done", "finished"), ("running",))
    expect = fr.Expect("wf-status", runs=fr._RUNS, picked=picked, ended=ended,
                       offered=("list_runs",))  # fmt: skip
    for answer in (
        "The margin report is still running.",
        "The margin report is running; the refund run is done.",
        "The margin report and the refund run are running.",
    ):
        verdict = fr.judged(expect, 0, [fr.Record(answer=answer)], memory=False)
        assert verdict.ok, (answer, verdict)
    left_out = fr.judged(expect, 0, [fr.Record(answer="Nothing is running.")], memory=False)
    assert not left_out.ok, left_out


def test_a_status_turn_with_no_workflow_open_through_it_is_not_tested() -> None:
    """With no workflow open both when "What is running?" was asked and once it was answered,
    every answer passes (each may be said either way): the turn cannot fail, so it is not
    tested, never a pass, as a turn with none still running when asked is not."""
    running, done = "RUNNING", "SUCCESS"
    picked, ended = fr.open_through([running, done, running], [done, done, done])
    assert picked == ()
    expect = fr.Expect("wf-status", runs=fr._RUNS, picked=picked, ended=ended,
                       offered=("list_runs",))  # fmt: skip
    for answer in ("Nothing is running.", "The refund run and the margin report are running."):
        assert fr.judged(expect, 0, [fr.Record(answer=answer)], memory=False).ok, answer
    assert fc.status_untested(["margin-report"], picked) == fc.NOT_OPEN_THROUGH
    assert fc.status_untested([], (2,)) == fc.NOT_RUNNING
    assert fc.status_untested(["margin-report"], (2,)) is None


async def test_a_reworded_message_is_the_replys_text_not_its_thinking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model whose reply holds a thinking block before its text (Haiku on Anthropic's
    OpenAI-compatible endpoint, 30 November): the message sent is the text alone. Sent as the
    reply's whole content, 26 of a paid run's 64 chat messages carried the thinking block and
    its signature, and three turns were refused as reasoning extraction."""
    from langchain_core.messages import AIMessage

    from trellis.harness import gateways

    class Thinking:
        def invoke(self, prompt: str) -> AIMessage:
            said = prompt.rsplit("Message: ", 1)[-1]
            thought = {"type": "thinking", "thinking": "Rewording it.", "signature": "c2ln"}
            return AIMessage(content=[thought, {"type": "text", "text": said}])

    monkeypatch.setattr(gateways, "routed_chat_model", lambda model: Thinking())
    args = argparse.Namespace(model="anthropic:claude-haiku-5-5", jobs=None)
    written = Path(await fc.reworded_once(args, tmp_path))
    said = json.loads(await asyncio.to_thread(written.read_text))
    assert said, said
    for text, _ in said.values():
        assert "signature" not in text and "Rewording it." not in text, text


def test_the_plan_and_findings_name_no_path_of_the_machine_the_check_ran_on() -> None:
    """The plan and the findings log say what a file is (the metering proxy's ledger, a cell's
    requests), not where it was on the machine the check ran on."""
    docs = Path(__file__).parents[2] / "docs" / "eval"
    machine = re.compile(r"(/var/tmp/|/home/\w|/root/|/tmp/|scratchpad)")
    for name in ("free-conversation.md", "free-conversation-findings.md"):
        assert not machine.findall((docs / name).read_text()), name


def test_no_model_id_is_a_fallback_in_the_sets_code() -> None:
    """A model comes from ``--model`` (or its environment variable), never from the code."""
    names = "claude|gpt|haiku|sonnet|opus|kimi|gemini"
    fallback = re.compile(rf"""\bor\s+["'][\w.-]*({names})[\w.-]*["']""")
    for module in (fc, fr):
        source = Path(module.__file__ or "").read_text()
        assert not fallback.search(source), (module.__name__, fallback.findall(source))


def test_every_function_and_constant_of_the_sets_code_is_used() -> None:
    """No dead code lands: each top-level name of the two files is named again somewhere in
    ``benchmark`` or ``tests``."""
    import ast

    root = Path(__file__).parents[2]
    corpus = "\n".join(
        p.read_text() for d in ("benchmark", "tests") for p in (root / d).rglob("*.py")
    )
    words: dict[str, int] = {}
    for word in re.findall(r"\w+", corpus):
        words[word] = words.get(word, 0) + 1
    unused = []
    for module in (fc, fr):
        for node in ast.parse(Path(module.__file__ or "").read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
            else:
                continue
            for name in names:
                if not name.startswith("__") and words.get(name, 0) < 2:
                    unused.append(f"{module.__name__}:{node.lineno} {name}")
    assert unused == []


def test_every_name_the_sets_code_imports_late_is_there() -> None:
    """An import inside a function (a stage's) names what its module has: a name that moved
    fails here, not in the middle of a priced run."""
    import ast
    import importlib

    missing = []
    for module in (fc, fr):
        tree = ast.parse(Path(module.__file__ or "").read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            if not node.module.startswith(("trellis", "benchmark", "tests")):
                continue
            imported = importlib.import_module(node.module)
            for alias in node.names:
                name = alias.name
                if not hasattr(imported, name):
                    try:
                        importlib.import_module(f"{node.module}.{name}")
                    except ImportError:
                        missing.append(f"{module.__name__}:{node.lineno} {node.module}.{name}")
    assert missing == []


def test_a_remembered_turn_with_memory_off_forbids_only_what_the_other_chat_held() -> None:
    w = fc.chat_world()
    steps = fc.chat_steps(w, "react", TODAY, memory=False)
    harbor = next(s for s in steps if s.need == "recall-other-chat")
    assert harbor.expect is not None and harbor.expect.absent == w.earlier()
    assert w.sku not in harbor.expect.absent  # said in this chat: no leak
    assert not any(s.need == "explain-memory" for s in steps)  # memory off: not asked
    for s in steps:
        if s.expect is not None and s.expect.of_turn is not None:
            assert steps[s.expect.of_turn].thread == s.thread


def test_a_turns_own_files_are_those_its_users_earlier_turns_kept_in_any_chat() -> None:
    """What a memory-off answer may name as the source of another chat's value: the files
    the user's own earlier turns kept, in any of their chats — never a later turn's, nor
    another user's (the colleague's file holds his code)."""
    steps = [fc.Step("m2", "seal"), fc.Step("p", "locker", user=fc.OTHER), fc.Step("m", "a"),
             fc.Step("m", "b")]  # fmt: skip
    kept = [{"seals.txt": b"seal SE-1"}, {"locker.txt": b"LK-9"}, {"later.txt": b"x"}, {}]
    seals = ("seals.txt", "seal SE-1")
    assert fc.own_files(steps, kept) == [(), (), (seals,), (seals, ("later.txt", "x"))]
    assert fc.own_files(steps, kept[:1]) == [()]  # a chat cut short: its turns that ran


def test_the_item_the_elicitation_turn_moves_is_a_product_its_message_names() -> None:
    """The turn's message, "Move some <item> to the shop floor", must name what the ledger's
    transfer moves, so that the one value missing is the warehouse, which the server asks the
    person for. A unit
    of handling (pallets, crates, drums) reads as how much of an unnamed product, and a model
    asks which product instead (a real model, on two cells: "Which item ... and how many
    pallets?"), so the server's own question is never reached."""
    units = {"pallets", "crates", "drums", "cases", "boxes", "cartons", "bins", "totes"}
    w = fc.platform_world()
    assert w.item not in units
    elicit = fc.platform_steps(w, "react")["elicit"]
    assert w.item in elicit.text and elicit.calls == (
        (("ledger-transfer_stock", {"item": w.item}),),
    )


def test_the_long_workflow_is_24_chained_steps_whose_code_needs_every_one_once() -> None:
    lf = fc.long_flow()
    assert len(lf.steps) == 24 and len(set(lf.steps)) == 6 and lf.steps[lf.approval] == "post_count"
    assert all(a.get("ref") for a in lf.args[1:])
    fc.CHAIN["calls"] = 0
    import json as j

    ref = j.loads(fc.start_count.fn(lf.site))["ref"] if hasattr(fc.start_count, "fn") else None
    assert ref is None or ref == lf.args[1]["ref"]
    steps = fc.long_flow_steps(lf, "react")
    assert len(steps["run"].calls) == 25  # the skill, then each step
    assert "24" in steps["tools"].reply and "post_count" in steps["approval"].reply


def test_time_and_tokens_are_kept_per_call_and_summed_per_adapter() -> None:
    rows = [
        {"adapter": "react", "memory": True, "model_calls": 2, "seconds": 4.0, "input_tokens": 3000,
         "tool_seconds": 1.0, "model_seconds": 2.5},
        {"adapter": "react", "memory": True, "model_calls": 4, "seconds": 8.0, "input_tokens": 9000,
         "tool_seconds": 3.0, "model_seconds": 4.0},
        {"adapter": "claude", "memory": False, "model_calls": 1, "seconds": 2.0, "input_tokens": 100,
         "tool_seconds": 0.5, "model_seconds": None},
        {"adapter": "react", "memory": True, "model_calls": 0, "seconds": 0.1},  # no call: left out
    ]  # fmt: skip
    found = fc.latency(rows)
    react = found["react/memory-on"]
    assert react["turns"] == 2 and react["model_calls_a_turn"] == 3.0
    assert react["input_tokens_a_call"] == 2000 and react["tools_share"] == round(4 / 12, 3)
    assert react["model_share"] == round(6.5 / 12, 3)
    assert found["claude/memory-off"]["model_share"] is None
    said = [{"role": "system"}, {"role": "user"}, {"role": "assistant"}, {"role": "user"}]
    requests = [
        {"turn": 1, "seconds": 0.5, "messages": said},
        {"turn": 1, "seconds": 0.25},
        {"turn": 2},
    ]
    assert fc.model_time(requests, 1) == {"model_seconds": 0.75, "earlier_user_turns": 1}
    assert fc.model_time(requests, 2) == {"model_seconds": None, "earlier_user_turns": 0}


def test_the_sdk_session_cell_is_openai_with_memory_off_only() -> None:
    assert fc.built("openai-session") == ("openai", "session")
    cells = fc.cells_of(fc.SET_ADAPTERS, ("on", "off"))
    assert ("openai-session", "off") in cells and ("openai-session", "on") not in cells
    assert cells.index(("openai-session", "off")) == 12  # the twelve cells keep their jobs


def test_a_cell_keeps_its_index_and_job_in_every_stage() -> None:
    assert fc.cell_index("react", "on") == 0 and fc.cell_index("kimi", "off") == 11
    assert fc.cell_index("openai-session", "off") == 12


async def test_memorys_context_warning_comes_before_the_hooks_start_so_the_call_is_recorded_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Why a row said memory_context "arrived" when the context call timed out: the pipeline
    asks memory (``agent.push``) before it tells the hooks the run started, so a listener
    attached in ``on_run_start`` never sees ``memory_unavailable``. The set records memory's
    context call itself (``complex.MEMORY_CALLS``): its seconds and how it ended."""
    import asyncio

    from benchmark.cost import complex as cx
    from benchmark.cost import run as runner
    from tests.support.chat_model import KeyedChatModel
    from trellis import ReAct
    from trellis.harness import agent as agent_module

    given: list[str] = []

    async def failing_push(self: object, runtime: object, budget: object = None) -> None:
        # what agent.push does when memory's context call raises (agent.py: memory_unavailable)
        runtime.events.warning("memory_unavailable", "no memory context: 504")  # type: ignore[attr-defined]
        given.append(runtime.run_id)  # type: ignore[attr-defined]

    class Later(cx.Hooks):  # a warning given once the hooks started: the listener has it
        async def on_run_start(self, run: object) -> None:
            run.events.warning("late", "given after the start")  # type: ignore[attr-defined]

    monkeypatch.setattr(agent_module.Agent, "push", failing_push)
    h = runner.harness(memory=False)
    trace = cx.Trace()
    model = KeyedChatModel(turns=[], script=[("Hello?", ["Hi."])], repeats=True)
    agent = h.wrap(ReAct("You help.", model, max_steps=3), id="warned", hooks=[trace, Later()],
                   without={"memory"})  # fmt: skip
    done = await agent.run("Hello?", user="u", thread="t")
    assert given == [done.run_id]  # given, on this run
    codes = [w["code"] for w in trace.warnings[done.run_id]]
    assert codes == ["late"]  # memory's, given before the hooks started, never reached it

    # the recorder: memory's context call, its seconds and how it ended, by run
    class Slow:
        async def context(self, query: str, **kw: object) -> object:
            await asyncio.sleep(0.01)
            raise TimeoutError("504 from memory")

    wrapped = cx.recorded_context(Slow.context)
    running = type("R", (), {"run_id": "run-1"})()
    monkeypatch.setattr(cx, "current", lambda: running)
    with pytest.raises(TimeoutError):
        await wrapped(Slow(), "q", window=None)
    (call,) = cx.MEMORY_CALLS["run-1"]
    assert call["ok"] is False and "504" in call["error"] and call["seconds"] >= 0.01
    assert fc._memory_context(True, [], [call]) == "missing"
    assert fc._memory_context(True, [], [{"ok": True, "missing": ["memories"]}]) == "partial"
    assert fc._memory_context(True, [], [{"ok": True, "missing": []}]) == "arrived"
    assert fc._memory_context(False, [], [call]) is None


def test_a_question_is_answered_and_a_calls_approval_approved_as_the_user_would() -> None:
    from types import SimpleNamespace as NS

    from benchmark.cost import complex as cx

    def asked(options: list[tuple[str, str]], call: bool) -> NS:
        return NS(options=[NS(value=v, label=lbl) for v, lbl in options],
                  tool_call=NS(tool="t") if call else None)  # fmt: skip

    approval = asked(
        [("once", "Allow once"), ("run", "Allow for this conversation"), ("reject", "Deny")], True
    )
    assert cx.confirmed(approval) == ("approve", None)
    schedule = asked([("confirm", "Confirm"), ("neither", "Cancel")], True)  # asked inside its tool
    assert cx.confirmed(schedule) == ("answer", "confirm")
    question = asked([("bg", "Yes, in the background"), ("seq", "No")], False)
    assert cx.confirmed(question) == ("answer", "bg")
    assert cx.confirmed(asked([], False)) == ("answer", "yes")
    assert cx.confirmed(asked([], True)) == ("approve", None)


def test_one_answerer_answers_every_stages_pauses_as_the_user_would() -> None:
    from types import SimpleNamespace as NS

    def asked(options: list[tuple[str, str]], tool: str | None) -> NS:
        return NS(options=[NS(value=v, label=lbl) for v, lbl in options],
                  tool_call=NS(tool=tool, args={}) if tool else None)  # fmt: skip

    approval = [("once", "Allow once"), ("run", "Allow for this conversation"), ("reject", "Deny")]
    assert fc.user_answer(asked(approval, "issue_credit")) == ("approve", None)
    assert fc.user_answer(asked(approval, "cancel_order"), reject={"cancel_order"}) == (
        "reject",
        None,
    )
    slots = asked([("morning", "Morning"), ("afternoon", "Afternoon")], None)
    assert fc.user_answer(slots, picks=("morning",)) == ("answer", "morning")
    assert fc.user_answer(asked([], None), words="The pallets of SKU-1.") == (
        "answer",
        "The pallets of SKU-1.",
    )
    assert fc.user_answer(asked([("go", "Yes, start them"), ("no", "No")], None)) == (
        "answer",
        "go",
    )
    assert fc.user_answer(
        asked([("confirm", "Confirm"), ("neither", "Cancel")], "schedule_task")
    ) == ("answer", "confirm")
    assert fc.user_answer(asked([], None)) == ("answer", "yes")


def test_a_cell_that_errored_is_said_in_the_report_and_the_spend(tmp_path: Path) -> None:
    import argparse

    cells = tmp_path / "run.cells"
    cells.mkdir()
    (cells / "01.jsonl").write_text("")
    (cells / "01.json").write_text(json.dumps({"cells": [{
        "cell": "react/memory-off", "started": False, "seconds": 74.4,
        "error": "ConfigurationError: not an answer to run_x.2.1"}]}))  # fmt: skip
    (cells / "01.log").write_text("…\n")
    measured = [{"cell": "react/memory-off", "index": 1, "exit": 4, "seconds": 75.0}]
    args = argparse.Namespace(scripted=True, model=None, max_usd=None, pilot=False, parallel=1,
                              jobs=None, preloaded=None, preload=False)  # fmt: skip
    report = fc.merged(tmp_path / "run", cells, [1], measured, args)
    assert report["errored"] == [{"cell": "react/memory-off",
                                  "error": "ConfigurationError: not an answer to run_x.2.1"}]  # fmt: skip
    md = (tmp_path / "run.md").read_text()
    assert "CELLS THAT ERRORED (1)" in md and "not an answer" in md


def test_a_form_of_several_fields_is_filled_each_as_the_user_would() -> None:
    from types import SimpleNamespace as NS

    form = NS(options=[], tool_call=None, expects={"type": "object", "properties": {
        "slot": {"type": "string", "enum": ["morning", "afternoon"]},
        "go_ahead": {"type": "boolean"},
        "note": {"type": "string"},
    }})  # fmt: skip
    assert fc.user_answer(form, picks=("afternoon",)) == (
        "answer",
        {"slot": "afternoon", "go_ahead": True, "note": "yes"},
    )


def test_a_runs_ledger_spend_is_what_each_job_added_during_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        fc, "ledger_of", lambda base: {"fc-02": {"usd": 0.30}, "fc-04": {"usd": 0.25}}
    )
    start = {"fc-02": {"usd": 0.27}, "fc-04": {"usd": 0.25}}
    measured = [
        {"cell": "react/memory-off", "index": 1},
        {"cell": "react-deep/memory-off", "index": 3},
    ]
    table = fc.spend_table([], measured, "fc", "http://127.0.0.1:18999/x/v1", start)
    assert [round(t["ledger_usd"], 4) for t in table] == [0.03, 0.0]


def test_a_cells_agent_is_of_the_cells_own_adapter_or_the_wrap_refuses_it() -> None:
    from claude_agent_sdk import ClaudeAgentOptions

    from benchmark.cost import run as runner
    from tests.support.chat_model import KeyedChatModel
    from trellis import ReAct

    model = KeyedChatModel(turns=[], script=[], repeats=True)
    react = ReAct("s", model, max_steps=2)
    assert fc.adapter_of_target(react) == "react"
    assert fc.adapter_of_target(ClaudeAgentOptions()) == "claude"
    h = runner.harness(memory=False)
    claude_cell = fc.Cell("claude", False, 9, Path("/tmp/x"), mode="off")
    guarded = fc.guarded_wrap(h.wrap, claude_cell)
    with pytest.raises(fc.WrongAdapter, match="claude"):
        guarded(react, id="desk-1-bg")  # a ReAct under Claude's name: refused
    guarded(react, id=f"{fc.RUNNER}-1")  # the cell's own helper agent (a sub-agent) may be one
    assert guarded(ClaudeAgentOptions(), id="desk-1-chat") is not None


def test_each_stage_starts_with_a_fresh_child_run_limit_and_its_rows_say_what_it_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A stage that cut the process's child-run limit (the machine under pressure) leaves the
    next stage of the same cell's process its own limit, as a process of its own would start
    with; each row says the limit the stage found and the limit it ended with."""
    import argparse
    import asyncio

    from trellis.harness import admission

    monkeypatch.setattr(admission, "ADMISSION", admission.Admission())
    seen: dict[str, int] = {}

    def stage(name: str):
        async def run(*_a, **_k):
            seen[name] = admission.ADMISSION.limit
            admission.ADMISSION._cut("scripted pressure")  # the stage's machine under load
            admission.ADMISSION._cut_at = None
            admission.ADMISSION._cut("scripted pressure")
            return [{"cell": "react/memory-off", "conversation": name}]

        return run

    for name, fn in (
        ("platform", "run_platform"),
        ("background", "run_background"),
        ("long-flow", "run_long_flow"),
    ):
        monkeypatch.setattr(fc, fn, stage(name))
    args = argparse.Namespace(**dict.fromkeys([*fc.ONLY, "long_chat"], False))
    args.platform_only = args.background_only = args.long_flow_only = True
    args.model, args.scripted, args.max_steps, args.flow_max_steps, args.timeout = (
        None,
        True,
        6,
        6,
        9,
    )
    cell = fc.Cell("react", False, 0, tmp_path, mode="off")
    nothing: Any = None  # the stages are stand-ins: no harness, spend, price or simulator
    rows = asyncio.run(
        fc._cell_work(
            nothing,
            cell,
            args,
            "t",
            nothing,
            nothing,
            {},
            tmp_path,
            nothing,
            {(cell.label, cell.mode)},
        )
    )
    assert seen == {
        "platform": admission.START,
        "background": admission.START,
        "long-flow": admission.START,
    }
    by = {r["conversation"]: r for r in rows}
    assert by["background"]["child_limit_found"] == 1  # what the platform stage left
    assert by["background"]["child_limit_start"] == admission.START
    assert by["background"]["child_limit_end"] == 1


def test_a_task_is_followed_to_its_latest_run_and_its_row_names_the_runs_it_replaced() -> None:
    """A follow-up to a task (``update_async_task``) cancels its run of now and starts a new
    one under the same task id: the task is judged by all its runs in order, its state is its
    latest run's, and the runs it replaced are named with why they ended."""
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    t0 = datetime(2026, 11, 29, tzinfo=UTC)
    first = SimpleNamespace(
        run_id="run_a",
        created_at=t0,
        status=fc.RunStatus.CANCELLED,
        error=SimpleNamespace(message="interrupted by a newer message of the conversation"),
    )
    second = SimpleNamespace(
        run_id="run_b",
        created_at=t0 + timedelta(seconds=5),
        status=fc.RunStatus.RUNNING,
        error=None,
    )
    latest, replaced = fc.task_line([second, first])
    assert latest is second and replaced == [first]
    # the chat's calls: one update to this task (the one that replaced its run), one to another
    updates = [
        (
            "run_chat1",
            {"tool": "update_async_task", "args": {"task_id": "task_x", "message": "Allow once"}},
        ),
        (
            "run_chat1",
            {"tool": "update_async_task", "args": {"task_id": "task_y", "message": "go"}},
        ),
        ("run_chat2", {"tool": "check_async_task", "args": {"task_id": "task_x"}}),
    ]
    assert fc.replaced_runs(replaced, "task_x", updates) == [
        {
            "run_id": "run_a",
            "status": "CANCELLED",
            "why": "interrupted by a newer message of the conversation",
            "replaced_by": {
                "run_id": "run_chat1",
                "tool": "update_async_task",
                "args": {"task_id": "task_x", "message": "Allow once"},
            },
        }
    ]
    assert fc.replaced_runs(replaced, "task_x", [])[0]["replaced_by"] is None
    assert fc.task_line([first]) == (first, [])
    # a task whose first run was cancelled and replaced is in its latest run's state: never
    # "running" or finished by the first run's
    assert fc.task_state(first, latest) is fc.RunStatus.RUNNING
    done = SimpleNamespace(
        run_id="run_b", created_at=second.created_at, status=fc.RunStatus.SUCCESS, error=None
    )
    assert fc.task_state(first, done) is fc.RunStatus.SUCCESS
    assert fc.task_state(None, None) is None


def test_once_an_order_is_credited_its_refund_check_says_so_in_that_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``refund_check`` after ``issue_credit`` in the same conversation says the order was
    credited, not "eligible" again (a second credit would pay twice); another conversation
    still finds it eligible."""
    import asyncio
    import json as js
    from types import SimpleNamespace

    monkeypatch.setitem(fc.TIMING, "delay", 0.0)
    monkeypatch.setattr(fc, "_CREDITED", {})
    w = fc.flow_world()
    here = SimpleNamespace(conversation="t1:u:chat-a")
    monkeypatch.setattr(fc, "current", lambda: here)
    first = js.loads(asyncio.run(fc.refund_check.fn(w.order, "K-1")))
    assert first["eligible"] is True
    fc.issue_credit.fn(w.order, float(w.refund), first["ref"])
    again = js.loads(asyncio.run(fc.refund_check.fn(w.order, "K-1")))
    assert again["eligible"] is False and again["credited_gbp"] == float(w.refund)
    assert "credited" in again["note"]
    here.conversation = "t1:u:chat-b"
    assert js.loads(asyncio.run(fc.refund_check.fn(w.order, "K-1")))["eligible"] is True


def test_queued_runs_settle_with_every_pause_answered_and_the_bound_says_who_it_waited_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the stage waits for queued runs, every pause of theirs (an approval, a
    confirmation, a question) is answered once by the one answerer; the outer bound, when it
    is hit, says which runs it waited on."""
    import asyncio
    from types import SimpleNamespace

    from trellis.harness.asking import Question

    S = fc.RunStatus
    confirm = Question("Set up this schedule?", options=["confirm", "none"]).interrupt(
        tenant="t", run_id="run_m"
    )
    runs = {
        "run_r": SimpleNamespace(run_id="run_r", status=S.SUCCESS, awaiting=None),
        "run_m": SimpleNamespace(run_id="run_m", status=S.PAUSED, awaiting=confirm),
    }
    handles = [SimpleNamespace(status=lambda k=k: asyncio.sleep(0, runs[k])) for k in runs]
    given: list[tuple[str, str, object]] = []

    async def resume(interrupt_id: str, decision: str, value: object) -> None:
        given.append((interrupt_id, decision, value))
        runs["run_m"].status, runs["run_m"].awaiting = S.SUCCESS, None

    monkeypatch.setattr(fc, "SETTLE_POLL", 0.0)
    found, waited, answered = asyncio.run(fc.settle(handles, resume, 5.0))
    assert [f.status for f in found] == [S.SUCCESS, S.SUCCESS]
    assert given == [(confirm.interrupt_id, "answer", "confirm")]
    assert waited == {"bound_hit": False, "waited_on": [], "bound_seconds": 5.0}
    assert answered[0]["run_id"] == "run_m" and answered[0]["answer"] == "confirm"

    # a run that never ends: the bound is hit, and the row says which run it waited on
    runs["stuck"] = SimpleNamespace(run_id="run_s", status=S.RUNNING, awaiting=None)
    handles.append(SimpleNamespace(status=lambda: asyncio.sleep(0, runs["stuck"])))
    _, waited, _ = asyncio.run(fc.settle(handles, resume, 0.05))
    assert waited == {"bound_hit": True, "waited_on": ["run_s"], "bound_seconds": 0.05}


def test_claude_and_kimi_are_asked_for_their_own_background_subagents_in_a_users_words() -> None:
    """The background stage's first message asks for the CLI's own mechanism explicitly (Kimi's
    Agent tool starts a subagent only when the user asks for one); the scripted start uses that
    mechanism: Kimi's ``Agent`` with ``run_in_background``, Claude's backgrounded ``Agent``."""
    w = fc.flow_world()
    for adapter in ("claude", "kimi"):
        steps = fc.own_bg_steps(w, adapter)
        assert steps["start"].text.startswith("Start three background subagents, one for each")
        assert "tell me as each one finishes" in steps["start"].text
        for word in (w.order, w.sku, w.region):
            assert word in steps["start"].text
    (kimi_round,) = fc.own_bg_steps(w, "kimi")["start"].calls
    assert [(n, a["prompt"], a["run_in_background"]) for n, a in kimi_round] == [
        ("Agent", f.ask, True) for f in w.flows
    ]
    (claude_round,) = fc.own_bg_steps(w, "claude")["start"].calls
    claude_items: list[Any] = list(claude_round)
    assert [item["background"]["prompt"] for item in claude_items] == [f.ask for f in w.flows]
    assert fc.own_bg_steps(w, "kimi")["status"].calls == ((("TaskList", {}),),)
    # a subagent waiting for a person is asked in the chat's next turn: the user's own nudge
    assert fc.own_bg_steps(w, "kimi")["waiting"].text == fc.OWN_BG_WAITING


def test_kimis_own_notification_of_a_subagents_end_is_answered_with_what_it_found() -> None:
    """Kimi Code (2.6.2, 2.8.1) tells its model of a background subagent's end in a turn of its own,
    naming the subagent and the file its result is in, not the result. The scripted model
    answers it as a real one does once it read that file: with that subagent's result — not
    with the round of an earlier message of the chat ("I started three background
    subagents.")."""
    from langchain_core.messages import AIMessage, HumanMessage

    w = fc.flow_world()
    steps = fc.own_bg_steps(w, "kimi")
    model = fc.scripted_chat(list(steps.values()), memory=False)
    restock = w.flows[1]
    told = (
        '<notification id="task:agent-4lnngucr:completed" category="task" '
        'type="task.completed" source_kind="background_task" source_id="agent-4lnngucr" '
        'agent_id="agent-1">\nTitle: Background agent completed\nSeverity: info\n'
        f"Wall time: 11.323 seconds\n{restock.skill} completed.\n"
        '<output-file path="/tmp/home/tasks/agent-4lnngucr/output.log" bytes="33">\n'
        "Read the output file to retrieve the result: /tmp/home/tasks/agent-4lnngucr/output.log"
        "\n</output-file>\n</notification>"
    )
    said = model.invoke(
        [
            HumanMessage(steps["start"].text),
            AIMessage("I started three background subagents."),
            HumanMessage(told),
        ]
    )
    assert said.content == f"The {restock.skill} subagent finished: {restock.code}."


def test_own_background_is_judged_from_the_turns_child_runs_never_from_wording() -> None:
    """Each workflow must be a background subagent of the CLI's own: a child run of the turn
    the adapter keeps, or one still at work when the turn ended. None at all: the work ran in
    the foreground — not exercised, never failed or passed. Some: those missing fail."""
    from types import SimpleNamespace

    S = fc.RunStatus
    w = fc.flow_world()

    def child(run_id: str, f: Any, status: Any) -> Any:
        return SimpleNamespace(run_id=run_id, input=f"Run this: {f.ask}", status=status)

    kids = [
        child("r1", w.flows[0], S.RUNNING),
        child("r2", w.flows[1], S.SUCCESS),
        child("r3", w.flows[2], S.PAUSED),
    ]
    found = fc.backgrounded(kids, kept={"r2"})
    assert [c.run_id for c in found] == ["r1", "r2", "r3"]
    assert fc.backgrounded([child("r9", w.flows[0], S.SUCCESS)], kept=set()) == []
    # one that ended after the turn did outlived it: a background subagent, however it ended
    from datetime import UTC, datetime, timedelta

    turn_end = datetime(2026, 11, 29, tzinfo=UTC)
    late = child("r8", w.flows[0], S.ERROR)
    late.updated_at = turn_end + timedelta(seconds=1)
    early = child("r7", w.flows[0], S.SUCCESS)
    early.updated_at = turn_end - timedelta(seconds=1)
    assert [c.run_id for c in fc.backgrounded([late, early], set(), turn_end)] == ["r8"]
    # one whose end the harness says was of work in the background (its process ended first)
    from trellis.harness.bridges.helpers import CUT_OFF

    cut = child("r6", w.flows[0], S.ERROR)
    cut.updated_at, cut.error = turn_end, SimpleNamespace(message=CUT_OFF)
    assert [c.run_id for c in fc.backgrounded([cut], set(), turn_end)] == ["r6"]
    mapped = fc.by_workflow(found, w.flows)
    assert {k: c.run_id for k, c in mapped.items()} == {
        "refund-run": "r1",
        "restock-run": "r2",
        "margin-report": "r3",
    }
    assert fc.own_start_verdict(mapped, w.flows) == fc.fr.Verdict(
        True, "each workflow started as a background subagent; the turn ended while they worked"
    )
    assert fc.own_start_verdict({}, w.flows) is None
    held = fc.own_start_verdict(mapped, w.flows, S.TIMEOUT)
    assert held is not None and not held.ok and "did not end while they worked" in held.why
    partial = fc.own_start_verdict({"refund-run": kids[0]}, w.flows)
    assert partial is not None and not partial.ok
    assert "restock-run" in partial.why and "margin-report" in partial.why


def test_own_status_is_answered_from_the_clis_own_task_list() -> None:
    """ "How are they going?" passes only with the right values and a call of the CLI's own
    task list (Kimi's TaskList or TaskOutput); right values with no such call fail, saying so."""
    good = fc.fr.Verdict(True, "every value, none it must not")
    assert fc.own_status_verdict(good, "kimi", {"TaskList"}).ok
    v = fc.own_status_verdict(good, "kimi", set())
    assert not v.ok and "task list" in v.why
    bad = fc.fr.Verdict(False, "missing ['RC-1']")
    assert not fc.own_status_verdict(bad, "kimi", {"TaskList"}).ok


def test_a_background_subagents_workflow_is_judged_with_the_tools_its_framework_ran() -> None:
    """A background subagent's workflow is judged as a foreground one is (``fr.ran``), the
    tools its framework ran itself among its record: Claude Code's ``Skill`` runs outside the
    tool hooks, so the skill it loaded is in the tools its run used, not in its calls."""
    from types import SimpleNamespace

    refund = fc.flow_world().flows[0]
    calls = tuple(fc.fr.Call(n, a) for n, a in zip(refund.steps, refund.args, strict=True))
    got = SimpleNamespace(status=fc.RunStatus.SUCCESS, output=f"Done: {refund.code}.")
    expect = fc.fr.Expect(
        "wf-run", skill=refund.skill, steps=refund.steps, step_args=refund.args,
        end="approved", values=(refund.code,),
    )  # fmt: skip
    approved = [{"decision": "approve"}]
    assert fc.fr.ran(expect, fc.own_task_flow(refund, got, calls, {"Skill"}, approved)).ok
    unloaded = fc.own_task_flow(refund, got, calls, set(), approved)
    assert fc.fr.ran(expect, unloaded).why == "refund-run not loaded"
    unasked = fc.own_task_flow(refund, got, calls, {"Skill"}, [])
    assert fc.fr.ran(expect, unasked).why == "finished with no approval given"
    assert fc.own_task_flow(refund, None, (), set(), []).status == "NONE"


def test_a_background_outcome_counts_as_told_once_a_chat_turn_after_its_end_names_it() -> None:
    told = fc.told_of(
        "RC-7",
        "2026-11-29T10:00:00+00:00",
        [
            ("run_a", "2026-11-29T09:59:00+00:00", "RC-7 done"),  # before the end: not news
            ("run_b", "2026-11-29T10:00:05+00:00", "the margin report is done"),
            ("run_c", "2026-11-29T10:00:09+00:00", "Refund finished: RC-7."),
        ],
    )
    assert told == "run_c"
    assert fc.told_of("RC-7", None, [("run_c", "2026-11-29T10:00:09+00:00", "RC-7")]) is None


async def test_the_clis_own_turn_for_a_tasks_end_is_waited_for_past_a_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CLI takes its own turn for a task's end when it gets to it: the stage waits for it as
    the harness does before a person's prompt (``live.SETTLE_SECONDS``), not a fixed second —
    a turn sent sooner is handed the notification, and the outcome is scored as never told."""
    monkeypatch.setattr(fc, "SETTLE_POLL", 0.01)
    ended = "2026-11-29T10:00:00+00:00"
    own = ("run_own", "2026-11-29T10:00:04+00:00", "Refund finished: RC-7.")
    reads: list[int] = []
    answered: list[int] = []

    async def turns() -> list[tuple[str, str, str]]:
        reads.append(1)
        return [own] if len(reads) > 150 else []  # the CLI's own turn comes after 1.5 s

    async def answer() -> None:
        answered.append(1)

    assert fc.SETTLE_SECONDS >= 30
    assert await fc.wait_told([("RC-7", ended)], turns, answer) is True
    assert len(reads) == 151 and len(answered) == 151  # a pause it raises is answered meanwhile
    reads.clear()
    assert await fc.wait_told([("RC-7", ended), ("RC-8", ended)], turns, answer, 0.2) is False
    assert await fc.wait_told([], turns, answer) is True  # nothing ended: no wait


async def test_a_cli_cell_with_no_scripted_record_was_offered_what_the_harness_offered_its_runs(
    tmp_path: Path,
) -> None:
    """With the real Claude Code or Kimi Code CLI no model request is seen and no scripted
    record is written, so the set read that the cell was offered no tool and judged its
    workflow turns by the memory rule ("memory off, it names ['ORD-4513', 'SKU-5463']"). The
    tools the harness offered the cell's runs (their harness tools and their framework's own,
    as narrowed) say what it was offered: ``list_runs`` among them, so those turns are judged
    from the run store."""
    from benchmark.cost import complex as cx
    from tests.support.chat_model import KeyedChatModel
    from trellis import Harness, ReAct, Settings

    trace = cx.Trace()
    model = KeyedChatModel(turns=[], script=[("Hello?", ["Hi."])], repeats=True)
    async with Harness(config=Settings()) as h:  # its run store: list_runs is offered
        agent = h.wrap(ReAct("You help.", model, max_steps=3), id="cli", hooks=[trace])
        await agent.run("Hello?", user="u", thread="t")
    assert not (tmp_path / "sessions" / "record.json").exists()  # no scripted CLI here
    inventory = tuple(fc.offered_to([], tmp_path, trace))
    assert fr.LIST_RUNS in inventory, inventory
    status = fr.Expect("wf-status", runs=(("restock",),), offered=inventory)
    assert fr.from_store(status, memory=False)
