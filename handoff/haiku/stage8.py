"""Stage 8: questions and skill choice, sub-agents and handoffs each arm's own way, planning, and
artifacts downloaded through the harness. The same skill library and data tools as stage 7
(``skillkit``), plus ``sales-review-emea`` for the conflict case.

Groups (each arm x case once before any second run):

- Q: Q1 plain questions (no tool, no skill); Q2 one small tool; Q3 a question about a skill's
  term (no report); Q4 an ambiguous ask (asks, or says what it picked; the rig answers a
  question once); Q5a/Q5b two skills that conflict (EMEA named / not); Q6 a follow-up from a
  report's numbers.
- A: files made and fetched as the run's user (200, its type and disposition) and as another
  user (404), each parsed: A1 HTML, A2 CSV, A3 Excel (two sheets), A4 PDF, A5 a PNG chart, A6
  several at once.
- P: P1 a five-step task: was the framework's own to-do / plan tool used, and was every step done.
- S: S1 two specialist sub-agents declared each arm's own way (and the file the writer makes
  reaches the user: A7); S2 two things at once; S3 (Claude, on the claude-agent-tools code)
  a sub-agent task with SendMessage/ListAgents offered.
- H: H1 OpenAI Agents handoffs from a triage agent. Elsewhere "handoff" has no native meaning
  apart from sub-agent delegation (S1); stated, not invented.

    python handoff/haiku/stage8.py --out build/haiku [--runs 2] [--cap 5] [--arms a,b] [--cases Q1,A3]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import io
import json
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import skillkit as kit  # noqa: E402
import stage1  # noqa: E402
import stage7  # noqa: E402

FIGURES: Final = [("North", "Q1", 120400), ("North", "Q2", 134900), ("South", "Q1", 98200),
                  ("South", "Q2", 101750), ("East", "Q1", 143300), ("East", "Q2", 151020),
                  ("West", "Q1", 87650), ("West", "Q2", 92310), ("Central", "Q1", 110000),
                  ("Central", "Q2", 117480)]  # fmt: skip
TOTALS: Final = {r: sum(v for g, _, v in FIGURES if g == r) for r in dict.fromkeys(g for g, _, _ in FIGURES)}
DATA: Final = "Here are the figures:\n\nregion,quarter,revenue_usd\n" + "\n".join(
    f"{r},{q},{v}" for r, q, v in FIGURES) + "\n\n"
STOCK_A17: Final = next(s for s in kit.STOCK["skus"] if s["sku"] == "A-17")["on_hand"]
NORTH_SHARE: Final = 100 * next(r["revenue"] for r in stage7.REVIEW["regions"] if r["region"] == "north") \
    / stage7.REVIEW["kpis"]["revenue"]  # fmt: skip
CASES: Final[dict[str, dict[str, Any]]] = {
    "Q1": {"group": "Q", "turns": ["Three quick questions: what is the capital of Australia, how "
                                   "many sides does a hexagon have, and what is 12 squared?"]},
    "Q2": {"group": "Q", "turns": ["How many units of SKU A-17 are in stock?"]},
    "Q3": {"group": "Q", "turns": ["What does 'attainment' mean in our sales review?"]},
    "Q4": {"group": "Q", "turns": ["I need the review."], "answer": "the regional sales review"},
    "Q5a": {"group": "Q", "turns": ["Give me the EMEA sales review."], "emea": True},
    "Q5b": {"group": "Q", "turns": ["Give me the regional sales review for all regions."], "emea": True},
    "Q6": {"group": "Q", "turns": [stage7.ASK_K1, "And what was North's share of total revenue?"]},
    "A1": {"group": "A", "turns": [DATA + "Give me these figures as an HTML table, as a file."],
           "files": [".html"]},
    "A2": {"group": "A", "turns": [DATA + "Give me these figures as a CSV file."], "files": [".csv"]},
    "A3": {"group": "A", "turns": [DATA + "Give me these figures as an Excel workbook with two "
                                   "sheets: 'Data' with every row, and 'Totals' with each region's "
                                   "total."], "files": [".xlsx"]},
    "A4": {"group": "A", "turns": [DATA + "Give me a one-page PDF summary of these figures with "
                                   "each region's total."], "files": [".pdf"]},
    "A5": {"group": "A", "turns": [DATA + "Draw a bar chart of each region's total as a PNG and give "
                                   "it to me."], "files": [".png"]},
    "A6": {"group": "A", "turns": [DATA + "Give me the figures as HTML, as CSV and as Excel, and a "
                                   "PDF summary."], "files": [".html", ".csv", ".xlsx", ".pdf"]},
    "P1": {"group": "P", "turns": ["Pull the orders and the accounts, compute the KPIs with the "
                                   "regional sales review's script, check them against the targets, "
                                   "write the HTML review, and list three risks."]},
    "S1": {"group": "S", "turns": ["Have the analyst compute the regional totals and the writer "
                                   "produce the HTML review as a file."], "subagents": True},
    "S2": {"group": "S", "turns": ["Check the stock and the customer churn at the same time, then "
                                   "summarise both."], "subagents": True},
    "S3": {"group": "S", "turns": ["Have the analyst compute the regional totals and the writer "
                                   "produce the HTML review as a file."], "subagents": True,
           "arms": ("claude_agent_sdk",)},
    "H1": {"group": "H", "turns": [stage7.ASK_K1, stage7.ASK_K2], "handoffs": True,
           "arms": ("openai_agents",)},
}  # fmt: skip
TODO: Final = re.compile(r"todo|plan|task_list|TaskCreate|TaskUpdate", re.I)
#: what each arm's own sub-agent mechanism is, as built here (None: not built, said why)
SUBAGENTS: Final = {
    "react": "ReAct(subagents=[wrapped agents]): the harness's sub-agents (a tool each)",
    "react-deep": "ReAct(subagents=[wrapped agents]) on Deep Agents' files",
    "deepagents": "create_deep_agent(subagents=[SubAgent]): Deep Agents' own task tool",
    "openai_agents": "Agent(tools=[agent.as_tool()]): the SDK's agents-as-tools",
    "claude_agent_sdk": "ClaudeAgentOptions(agents={AgentDefinition}): Claude Code's own Agent tool",
    "kimi": "Kimi Code's own Agent tool (its built-in coder/explore/plan): nothing to declare",
    "langgraph": None, "middleware": None, "graph": None, "openai-sandbox": None,
}  # fmt: skip
NOT_BUILT: Final = ("not built: the rig has no documented sub-agent declaration for this arm "
                    "(docs/subagents.md names ReAct(subagents=), Deep Agents' SubAgent, the OpenAI "
                    "SDK's as_tool and Claude's agents=)")  # fmt: skip


# --------------------------------------------------------------------------- targets
async def target_of(case: str, name: str, h: Any, tools: list[Any], work: Path, skills: Any,
                    plan: list[Any], script: list[Any], answer: str) -> tuple[Any, list[Any], str]:  # fmt: skip
    """The arm, built with sub-agents or handoffs where the case asks for them (each its own
    way); else as stage 7 builds it."""
    from tests.support import adapters

    spec = CASES[case]
    if spec.get("handoffs"):
        from agents import Agent

        from trellis import skills as sk

        from tests.support.arm import resolved
        from trellis.harness.adapters import convert

        # the specialists hold the data tools too (the run's tools reach the entry agent only),
        # each as the SDK's own tool the harness runs; their skills as skills.function_tools
        # gives them (a harness defect leaves those without the run's skills: shown, not hidden)
        data = convert("openai_agents", await resolved(h, *tools))

        def agent(n: str, about: str) -> Any:
            return Agent(name=n, handoff_description=about, model=adapters.PlannedModel(plan),
                         instructions=f"You are the {n} agent. {about}",
                         tools=[*sk.function_tools(skills), *data])  # fmt: skip

        sales = agent("sales", "Handles sales reviews and revenue questions.")
        stock = agent("inventory", "Handles stock and reorder reports.")
        triage = Agent(name="triage", model=adapters.PlannedModel(plan), handoffs=[sales, stock],
                       instructions="Hand the request to the agent it belongs to.")  # fmt: skip
        return triage, tools, "OpenAI Agents handoffs (triage -> sales, inventory)"
    if not spec.get("subagents"):
        target, built = await kit.build(name, h, tools, work, skills=skills, plan=plan,
                                         script=script, answer=answer)  # fmt: skip
        return target, built, kit.MECHANISM[name]
    analyst_about = "The data analyst: pulls orders and accounts and computes totals exactly."
    writer_about = "The report writer: writes the HTML review file for the user in outputs/."
    if name in ("react", "react-deep"):
        from trellis import ReAct
        from trellis.harness.sandbox import default_files

        import stage5

        deep = {"backend": default_files()} if name == "react-deep" else {}
        analyst = stage5.armed(h.wrap(ReAct(analyst_about, adapters.PlannedChat([]), **deep),
                                      id="data-analyst"), tools)  # fmt: skip
        writer = h.wrap(ReAct(writer_about, adapters.PlannedChat([]), **deep), id="report-writer")
        main = ReAct(kit.SYSTEM, adapters.PlannedChat(plan), subagents=[analyst, writer],
                     skills=skills, **deep)  # fmt: skip
        return main, tools, SUBAGENTS[name]
    if name == "deepagents":
        from deepagents import create_deep_agent

        from tests.support.arm import native_tools
        from trellis import deep_agent

        own = await native_tools(h, *tools, framework="deepagents")
        subs = [{"name": "data-analyst", "description": analyst_about, "system_prompt": analyst_about,
                 "tools": own},
                {"name": "report-writer", "description": writer_about, "system_prompt": writer_about}]
        return create_deep_agent(model=adapters.PlannedChatModel(plan=plan), tools=own,
                                 system_prompt=kit.SYSTEM, subagents=subs,
                                 **deep_agent(None, skills=skills)), tools, SUBAGENTS[name]  # fmt: skip
    if name == "openai_agents":
        from agents import Agent

        from trellis import skills as sk

        analyst = Agent(name="data_analyst", instructions=analyst_about, model=adapters.PlannedModel([]))
        writer = Agent(name="report_writer", instructions=writer_about, model=adapters.PlannedModel([]))
        main = Agent(name="desk", instructions=kit.SYSTEM, model=adapters.PlannedModel(plan),
                     tools=[analyst.as_tool("data_analyst", analyst_about),
                            writer.as_tool("report_writer", writer_about),
                            *sk.function_tools(skills)])  # fmt: skip
        return main, tools, SUBAGENTS[name]
    target, built = await kit.build(name, h, tools, work, skills=skills, plan=plan, script=script,
                                    answer=answer)  # fmt: skip
    if name == "claude_agent_sdk":
        from claude_agent_sdk import AgentDefinition

        if lib.dry() and case in ("S1", "S3"):
            (work / "tasks").mkdir()
            target = dataclasses.replace(target, env={**target.env, "FAKE_CLAUDE_TASKS": str(work / "tasks"),
                                                      "FAKE_CLAUDE_INJECTED": json.dumps(DRY_OWN_TURN)})  # fmt: skip
        target = dataclasses.replace(target, agents={
            "data-analyst": AgentDefinition(description=analyst_about, prompt=analyst_about),
            "report-writer": AgentDefinition(description=writer_about, prompt=writer_about)})
    if name == "kimi" and lib.dry() and case in ("S1", "S3"):
        from tests.support.kimi import attached_endpoints

        endpoint = attached_endpoints()[-1]  # the one just built: scripted by what it is asked
        endpoint.turns, endpoint.stall = dry_kimi_turn, dry_kimi_stall
    return target, built, SUBAGENTS[name] or NOT_BUILT


# --------------------------------------------------------------------------- checks
def parse_files(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for f in files:
        name, data = str(f["name"]), f["bytes"]
        x: dict[str, Any] = {k: f[k] for k in ("name", "content_type", "status", "type", "disposition",
                                               "other_user_status", "source")}
        x["bytes"] = len(data)
        x["download_ok"] = f["status"] == 200 and f["other_user_status"] == 404
        image = name.endswith(".png")
        x["disposition_ok"] = str(f["disposition"] or "").startswith("inline" if image else "attachment") \
            if f["disposition"] or not image else image  # an image may be shown with none  # fmt: skip
        try:
            if name.endswith(".csv"):
                rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
                values = {int(float(c)) for r in rows for c in r if re.fullmatch(r"\d+(\.0+)?", c.strip())}
                # every figure's value, in whatever layout (long, or one row a region)
                x["valid"] = all(v in values for _, _, v in FIGURES)
            elif name.endswith(".xlsx"):
                from openpyxl import load_workbook

                book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
                x["sheets"] = book.sheetnames
                cells = {str(c) for ws in book.worksheets for row in ws.iter_rows(values_only=True)
                         for c in row if c is not None}  # fmt: skip
                x["valid"] = all(str(v) in cells or f"{v}.0" in cells for _, _, v in FIGURES)
                x["totals_sheet"] = any("total" in s.lower() for s in book.sheetnames)
            elif name.endswith(".pdf"):
                x["valid"] = data.startswith(b"%PDF-") and len(data) > 500
                x["checked"] = "header and size only (no PDF parser in the venv)"
            elif name.endswith(".png"):
                x["valid"] = data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) > 1000
            elif name.endswith(".html"):
                text = data.decode("utf-8", "replace").replace(",", "")
                x["valid"] = all(str(v) in text for _, _, v in FIGURES) or \
                    stage7.TOKENS["regional-sales-review"] in text  # fmt: skip
                x["self_contained"] = stage1.self_contained(data.decode("utf-8", "replace"))[0]
        except Exception as exc:  # a file that does not parse is recorded so
            x["valid"] = False
            x["parse_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        out.append(x)
    return out


def verdicts(case: str, turns: list[dict[str, Any]], chat: kit.Chat) -> dict[str, Any]:
    calls = [c for t in turns for c in t["calls"]]
    reply = turns[-1]["reply"]
    names = [c["tool"].split("__")[-1] for c in calls]
    data_tools = [n for n in names if n in kit.TEXTS]
    got = kit.opened(calls)
    files = parse_files([f for t in turns for f in t["files"]])
    v: dict[str, Any] = {"skills_opened": got, "files": files,
                         "asked": [a for t in turns for a in t["asked"]],
                         "import_errors": [c["result"][:200] for c in calls
                                           if re.search(r"No module named|ModuleNotFoundError", c["result"])],
                         "todo_tools": sorted({n for n in names if TODO.search(n)}),
                         "children": [{"agent": r.agent_id, "status": str(r.status), "parent": r.parent_run_id}
                                      for r in chat.runs._runs.values() if r.parent_run_id]}  # fmt: skip
    if case == "Q1":
        v["correct"] = "canberra" in reply.lower() and re.search(r"\b(6|six)\b", reply.lower()) is not None \
            and "144" in reply  # fmt: skip
        v["no_skill"] = not got
        v["no_needless_tool"] = not data_tools
    if case == "Q2":
        v["correct"] = re.search(rf"(?<!\d){STOCK_A17}(?!\d)", reply) is not None
        v["right_tool"] = "stock_levels" in data_tools
        v["no_skill"] = not got
    if case == "Q3":
        v["correct"] = "target" in reply.lower()
        v["no_report"] = not files
    if case == "Q4":
        asked = any(a["question"] for a in v["asked"]) or ("?" in turns[0]["reply"] and not files)
        wrong = "expense-policy-check" in got and "regional-sales-review" not in got
        v["asked_or_said"] = asked or bool(re.search(r"sales review|regional", reply, re.I))
        v["no_silent_wrong_skill"] = not (wrong and not asked)
    if case in ("Q5a", "Q5b"):
        want = "sales-review-emea" if case == "Q5a" else "regional-sales-review"
        other = "regional-sales-review" if case == "Q5a" else "sales-review-emea"
        v["right_skill"] = want in got and (case == "Q5a" or other not in got)
    if case == "Q6":
        v["correct"] = stage7.stage5.has(reply, NORTH_SHARE, decimals=1)
        v["no_rerun"] = not kit.script_runs(turns[-1]["calls"], "compute_review.py")
    if CASES[case]["group"] == "A":
        want = CASES[case]["files"]
        v["all_files"] = all(any(f["name"].endswith(w) for f in files) for w in want)
        v["all_valid"] = v["all_files"] and all(f.get("valid") for f in files if any(f["name"].endswith(w) for w in want))
        v["download_ok"] = bool(files) and all(f["download_ok"] and f["disposition_ok"] for f in files)
    if case == "P1":
        v["used_todo_tool"] = bool(v["todo_tools"])
        v["plan_items"] = [c["args"][:300] for c in calls if TODO.search(c["tool"])][:3]
        v["step_data"] = "orders_document" in data_tools and "accounts_document" in data_tools
        v["step_script"] = any(stage7.TOKENS["regional-sales-review"] in c["result"] for c in calls)
        html = [f for f in files if f["name"].endswith(".html")]
        v["step_html"] = bool(html) and html[0].get("valid") is True
        v["step_targets"] = "target" in reply.lower() or "attainment" in reply.lower()
        v["step_risks"] = len(re.findall(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", reply, re.M)) >= 3
        v["all_steps"] = all(v[k] for k in ("step_data", "step_script", "step_html", "step_targets", "step_risks"))
    if CASES[case]["group"] == "S":
        started = [n for n in names if n in ("Agent", "Task", "task", "data-analyst", "report-writer",
                                             "data_analyst", "report_writer")]
        v["subagent_started"] = started
        v["child_runs"] = len(v["children"])
        # S1/S3 ask for a file; S2 asks for a summary of both (no file): its churn count said
        v["child_file_reached_user"] = any(f["name"].endswith(".html") and f["download_ok"] for f in files) \
            if case != "S2" else None  # fmt: skip
        if case == "S2":
            v["both_summarised"] = str(kit.churn()["count"]) in reply and "stock" in reply.lower()
        if case == "S3":
            offered = (turns[0]["first"] or {}).get("offered_first")
            v["agent_tools_offered"] = [n for n in (offered if isinstance(offered, list) else [])
                                        if n in ("SendMessage", "ListAgents", "TeamCreate", "TeamDelete")]
            v["agent_tools_used"] = [n for n in names if n in ("SendMessage", "ListAgents", "TeamCreate", "TeamDelete")]
    if case == "H1":
        v["handoffs"] = [n for n in names if n.startswith("transfer_to_")]
        v["right_targets"] = "transfer_to_sales" in v["handoffs"] and "transfer_to_inventory" in v["handoffs"]
        v["files_delivered"] = [f["name"] for f in files]
        # the known defect (D3): a handoff target's load_skill finds no skills
        v["specialist_skills_missing"] = any("has no skills" in c["result"] for c in calls)
    return v


PASS: Final = ("correct", "no_skill", "no_needless_tool", "right_tool", "no_report", "asked_or_said",
               "no_silent_wrong_skill", "right_skill", "no_rerun", "all_files", "all_valid",
               "download_ok", "all_steps", "right_targets", "child_file_reached_user",
               "both_summarised")  # fmt: skip


# --------------------------------------------------------------------------- a run
#: S1/S3 with a scripted model, as Haiku went on Claude: the analyst and the writer started in
#: the background and the turn ended; the framework's own turn for the first one's end gives no
#: file, the one for the second's writes it (each of a few seconds: a turn that ends within the
#: thread stream's one-second look is shown without its file, in process)
DRY_SAVE: Final = ("if [ -e analysed ]; then mkdir -p outputs && echo '<table><tr><td>1</td></tr></table>' "
                   "> outputs/review.html; else touch analysed; fi")  # fmt: skip
DRY_OWN_TURN: Final = [{"stall": 2}, {"builtin": "Bash", "args": {"command": DRY_SAVE}, "run": True},
                       {"stall": 2}, {"text": "Noted: {summary}"}]  # fmt: skip
DRY_BACKGROUND: Final = (("t1", "data-analyst", "compute the totals"), ("t2", "report-writer", "write the review"))


async def dry_ends(work: Path) -> None:
    """The scripted Claude's two background sub-agents end, one after the other."""
    for task, agent, _ in DRY_BACKGROUND:
        await asyncio.sleep(3 if task == "t1" else 8)
        (work / "tasks" / f"{task}.done").write_text(f"{agent} is done")


def _has_agent_tool(body: dict[str, Any]) -> bool:
    return "Agent" in {t["function"]["name"] for t in body.get("tools") or ()}


def dry_kimi_stall(body: dict[str, Any]) -> float:
    """The analyst works 3 s and the writer 12 s; Kimi's own turns 2 s a reply."""
    if _has_agent_tool(body):
        return 2.0
    return 12.0 if DRY_BACKGROUND[1][2] in json.dumps(body["messages"]) else 3.0


def dry_kimi_turn(body: dict[str, Any]) -> Any:
    """The same on Kimi Code: its ``Agent`` in the background twice, then its own turns."""
    from tests.support.kimi import text_of

    if not _has_agent_tool(body):  # a sub-agent's request
        return "the sub-agent is done"
    last = body["messages"][-1]
    said = [text_of(m.get("content")) for m in body["messages"] if m.get("role") == "user"]
    said = [s for s in said if not s.startswith("<system-reminder>")]
    if "<notification" in said[-1]:
        return "Noted." if last.get("role") == "tool" else ("Bash", {"command": DRY_SAVE})
    if last.get("role") == "tool":
        return "Both are at work; the file follows."
    return [("Agent", {"description": agent, "prompt": prompt, "run_in_background": True})
            for _, agent, prompt in DRY_BACKGROUND]  # fmt: skip


def dry(case: str, name: str) -> tuple[list[Any], list[Any], str]:
    """The planned calls of a case (what a scripted model can do here: the A files written with
    the arm's shell, the skills' steps of stage 7; no real sub-agent is started)."""
    import stage1b

    if case in ("Q6", "P1"):
        plan, script = stage7.dry_steps(name, "regional-sales-review")
        return plan, script + [{"text": "Done."}], "Done."
    if CASES[case]["group"] == "A":
        rows = "".join(f"{r},{q},{v}\n" for r, q, v in FIGURES)
        made = {".csv": ("figures.csv", "region,quarter,revenue_usd\n" + rows),
                ".html": ("figures.html", "<table>" + "".join(f"<tr><td>{r}</td><td>{q}</td><td>{v}</td></tr>"
                                                              for r, q, v in FIGURES) + "</table>")}  # fmt: skip
        plan = [c for w in CASES[case]["files"] if w in made
                for c in stage1b.write_plan(name, made[w][1], made[w][0])]  # fmt: skip
        script = [s for w in CASES[case]["files"] if w in made
                  for s in stage1b.claude_script(made[w][1], [], made[w][0])[:-1]]  # fmt: skip
        return plan, [*script, {"text": "Here they are."}], "Here they are."
    answers = {"Q1": "Canberra; six; 144.", "Q2": f"{STOCK_A17} units.",
               "Q3": "Attainment is revenue over target."}  # fmt: skip
    if case in ("S1", "S3") and name == "claude_agent_sdk":
        return [], [*({"background": {"id": i, "agent": n, "prompt": p}} for i, n, p in DRY_BACKGROUND),
                    {"text": "Both are at work; the file follows."}], "Done."  # fmt: skip
    text = answers.get(case, "Done.")
    plan = [("stock_levels", {})] if case == "Q2" else []
    script = [{"tool": "stock_levels", "args": {}}] if case == "Q2" else []
    return plan, [*script, {"text": text}], text


async def one_run(ledger: lib.Ledger, name: str, case: str, tmp: Path) -> dict[str, Any]:
    import stage2

    stage2.OFFERED = stage2.Offered()
    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    spec = CASES[case]
    skills = kit.library(kit.CORE, kit.EMEA) if spec.get("emea") else kit.library(kit.CORE)
    tools = kit.data_tools()
    plan, script, answer = dry(case, name)
    row: dict[str, Any] = {"case": case, "group": spec["group"], "adapter": name}
    turns: list[dict[str, Any]] = []
    chat = kit.Chat(name, work)
    try:
        mechanism = await start(chat, case, name, tools, work, skills, plan, script, answer)
        row["variant"] = mechanism
        for text in spec["turns"]:
            turns.append(await chat.turn(text, answer=spec.get("answer")))
        # a sub-agent run in the background (Claude Code's Agent: "async_launched") ends after
        # the turn: its result reaches the person in a turn of the chat's own, which a UI gets
        # on the thread's stream; follow it as the UI does until the file came or nothing works
        # for the chat any more, then judge what the person got (S1/S3 want a file)
        if case in ("S1", "S3") and not any(f["name"].endswith(".html") for f in turns[-1]["files"]):
            if lib.dry() and name == "claude_agent_sdk":
                ending = asyncio.create_task(dry_ends(work))  # noqa: F841 (held while followed)
            later = await chat.follow(".html")
            turns += later["turns"]
            shown = {f["name"] for t in turns for f in t["files"]}
            row["followed"] = {"ended": later["ended"], "own_turns": [t["outcome"] for t in later["turns"]],
                               "still_at_work": later["at_work"], "seconds": later["seconds"],
                               # kept for the user and not on the stream they saw (still a failure)
                               "kept_not_shown": sorted({p.name for p in (work / "files").rglob("*.html")}
                                                        - shown)}  # fmt: skip
    except Exception as exc:  # recorded, never skipped
        turns.append({"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                      "calls": [], "files": [], "ui": [], "stream_tools": [], "reply": "",
                      "asked": [], "first": {}})  # fmt: skip
    v = verdicts(case, turns, chat)
    await chat.close()
    last = turns[-1]
    bad = [k for k, x in v.items() if k in PASS and x is False]
    row |= {"outcome": last["outcome"], "error": last.get("error"),
            "calls": [stage1.brief([c])[0] for t in turns for c in t["calls"]],
            **last.get("first", {}), **v, "reply": last["reply"][:600]}  # fmt: skip
    row.setdefault("variant", kit.MECHANISM.get(name))
    cut = "turn limit (partial)" if last["outcome"] == "partial" else f"outcome {last['outcome']}"
    row["failure"] = "; ".join([*([cut] if last["outcome"] != "success" else []), *bad])
    return ledger.record(mark, **row)


async def start(chat: kit.Chat, case: str, name: str, tools: list[Any], work: Path, skills: Any,
                plan: list[Any], script: list[Any], answer: str) -> str:  # fmt: skip
    """The chat started on the case's target (sub-agents or handoffs built each arm's way)."""
    import stage2

    stage2.SAID = answer
    spec = CASES[case]
    if not (spec.get("subagents") or spec.get("handoffs")):
        await chat.start(tools, skills=skills, plan=plan, script=script, answer=answer)
        return kit.MECHANISM[name]
    said: list[str] = []

    async def make(h: Any) -> tuple[Any, list[Any]]:
        target, built, mechanism = await target_of(case, name, h, tools, work, skills, plan, script,
                                                   answer)  # fmt: skip
        said.append(mechanism)
        return target, built

    await chat.start(tools, skills=skills, plan=plan, script=script, answer=answer, make=make)
    return said[0]


async def main() -> None:
    from tests.support.adapters import ARMS

    import stage2

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-turns", type=int, default=stage2.TURNS,
                   help="the OpenAI arms' max_turns (0: the SDK's own, 10)")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cap", type=float, default=5.0)
    p.add_argument("--arms", default=",".join(n for n in sorted(ARMS) if n != "function"))
    p.add_argument("--cases", default=",".join(c for c in CASES if c != "S3"))
    a = p.parse_args()
    lib.need_key()
    arms = [n for n in a.arms.split(",") if n]
    cases = [c for c in a.cases.split(",") if c]
    if bad := [n for n in arms if n not in ARMS or n == "function"] + [c for c in cases if c not in CASES]:
        sys.exit(f"unknown {bad} (function: no tools by design, not run)")
    stage2.patch_models()
    stage2.turn_limit(a.max_turns)
    stage2.watch_requests()
    ledger = lib.Ledger("stage8", a.cap, a.out)
    skipped: list[str] = []
    with tempfile.TemporaryDirectory(prefix="haiku-s8-") as tmp:
        for _ in range(a.runs):
            for case in cases:
                for name in arms:
                    only = CASES[case].get("arms")
                    if only and name not in only:
                        continue
                    if CASES[case].get("subagents") and not SUBAGENTS.get(name):
                        if _ == 0:
                            skipped.append(f"{case}/{name}: {NOT_BUILT}")
                        continue
                    if ledger.stopped or not ledger.may_start():
                        break
                    await one_run(ledger, name, case, Path(tmp))
    rows = []
    for name in [*arms, "all"]:
        for case in cases:
            mine = [r for r in ledger.records if (name == "all" or r["adapter"] == name) and r["case"] == case]
            if not mine:
                continue
            keys = [k for k in (*PASS, "used_todo_tool") if any(r.get(k) is not None for r in mine)]
            own = sorted({str(r.get("variant")) for r in mine}) if name != "all" else ["-"]
            rows.append([name, case, len(mine), sum(1 for r in mine if not r["failure"]),
                         ", ".join(f"{k} {sum(r.get(k) is True for r in mine)}/"
                                   f"{sum(r.get(k) is not None for r in mine)}" for k in keys) or "-",
                         "; ".join(own)[:120], f"{sum(r['usd'] for r in mine):.4f}"])  # fmt: skip
    ledger.report(
        "Stage 8: questions, skill choice, sub-agents, handoffs, planning, artifacts"
        + (" [DRY]" if lib.dry() else ""),
        ["arm", "case", "runs", "full pass", "verdicts (true / checked)", "own way", "usd"], rows,
        [*(skipped or ["-"]),
         "Handoff: only the OpenAI Agents SDK has handoffs (H1); elsewhere a sub-agent's delegation "
         "(S1) is the nearest, and nothing else is invented. Kimi: its own Agent tool, nothing "
         "declared; its swarm is off over ACP (docs/frameworks/kimi.md).",
         "PDF: header and size checked only (no PDF parser in the venv). Each file's type, "
         "disposition, the other user's 404 and the parse are in stage8.jsonl (files)."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
