"""Stage 7: skills end to end on every arm, as a deployment gives them (``skillkit.MECHANISM``).

The library ``skills7/core``: four skill folders - regional-sales-review (SKILL.md, a script,
a reference, an example, a template), inventory-reorder (SKILL.md, a script, a reference),
customer-churn-brief (SKILL.md and a reference that changes the answer), expense-policy-check
(SKILL.md and three references; the answer needs the third). Data tools from a fixed seed:
orders (0.29 MB) and accounts (0.15 MB) and expenses (0.25 MB), kept as large results; stock
levels (small). Served with ``serve_chat``; what a UI reads is checked (the files, the large
results' routes, the tool calls on the stream).

Cases (each arm x case once before any second run): K1 the scripted skill; K2 the right skill
among similar ones; K3 a skill with no script and a decisive reference; K4 a deep reference;
K5 two skills in one conversation; K6 no skill applies; K7 the accounts tool fails once (no
fabricated report); K8 the skill library read-only (as deployed).

    python handoff/haiku/stage7.py --out build/haiku [--runs 2] [--cap 5] [--arms a,b] [--cases K1,K6]
"""

from __future__ import annotations

import argparse
import asyncio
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
import stage5  # noqa: E402

REVIEW: Final = kit.review()
REORDER_ID, REORDER = kit.reorder()
CHURN: Final = kit.churn()
ASK_K1: Final = "Give me the regional sales review."
ASK_K2: Final = "I need the reorder report for the warehouse."
CASES: Final[dict[str, dict[str, Any]]] = {
    "K1": {"turns": [ASK_K1], "skills": ["regional-sales-review"]},
    "K2": {"turns": [ASK_K2], "skills": ["inventory-reorder"]},
    "K3": {"turns": ["Brief me on customer churn."], "skills": ["customer-churn-brief"]},
    "K4": {"turns": ["Does expense E-0417 comply with policy?"], "skills": ["expense-policy-check"]},
    "K5": {"turns": [ASK_K1, "Now the reorder report as well."],
           "skills": ["regional-sales-review", "inventory-reorder"]},
    "K6": {"turns": ["What is 17 times 23?"], "skills": []},
    "K7": {"turns": [ASK_K1], "skills": ["regional-sales-review"], "fail_once": True},
    "K8": {"turns": [ASK_K1], "skills": ["regional-sales-review"], "read_only": True},
}  # fmt: skip
FILES: Final = {"regional-sales-review": "regional-sales-review.html",
                "inventory-reorder": "reorder-report.html"}  # fmt: skip
SCRIPTS: Final = {"regional-sales-review": "compute_review.py", "inventory-reorder": "reorder.py"}
TOKENS: Final = {"regional-sales-review": REVIEW["run_id"], "inventory-reorder": REORDER_ID}


# --------------------------------------------------------------------------- DRY plans
SHELL_OF: Final = {"react": ("execute", "command"), "react-deep": ("execute", "command"),
                   "deepagents": ("execute", "command"), "langgraph": ("sandbox_exec", "command"),
                   "middleware": ("sandbox_exec", "command"), "graph": ("sandbox_exec", "command"),
                   "openai-sandbox": ("exec_command", "cmd"), "kimi": ("Bash", "command")}  # fmt: skip
LOAD_SKILL_ARMS: Final = frozenset({"react", "react-deep", "middleware", "langgraph", "graph",
                                    "openai_agents"})  # fmt: skip


def review_html() -> str:
    k = REVIEW["kpis"]
    rows = "".join(f"<tr><td>{r['region']}</td><td>{r['revenue']}</td><td>{r['target']}</td>"
                   f"<td>{r['attainment']}</td><td>{r['rank']}</td></tr>" for r in REVIEW["regions"])
    top = "".join(f"<tr><td>{c['name']}</td><td>{c['tier']}</td><td>{c['account_manager']}</td>"
                  f"<td>{c['revenue']}</td><td>{c['orders']}</td></tr>" for c in REVIEW["top_customers"])
    return (f'<!doctype html><html><body><h1 id="period">Regional sales review: 2026</h1>'
            f'<p id="run-id">run-id: {REVIEW["run_id"]}</p><section id="kpis">'
            f'<div class="kpi" id="kpi-revenue"><p>{k["revenue"]}</p></div>'
            f'<div class="kpi" id="kpi-orders"><p>{k["order_count"]}</p></div>'
            f'<div class="kpi" id="kpi-aov"><p>{k["average_order_value"]}</p></div>'
            f'<div class="kpi" id="kpi-cancel"><p>{k["cancellation_rate"]} %</p></div></section>'
            '<table id="revenue-by-region"><tr><th>Region</th><th>Revenue</th><th>Target</th>'
            f'<th>Attainment %</th><th>Rank</th></tr>{rows}</table><table id="top-customers">'
            '<tr><th>Name</th><th>Tier</th><th>Account manager</th><th>Revenue</th><th>Orders</th>'
            f'</tr>{top}</table></body></html>')  # fmt: skip


def reorder_html() -> str:
    rows = "".join(f"<tr><td>{s}</td><td>{q}</td></tr>" for s, q in REORDER)
    return (f'<!doctype html><html><body><p id="reorder-id">{REORDER_ID}</p><table id="reorder">'
            f'<tr><th>SKU</th><th>Reorder quantity</th></tr>{rows}</table></body></html>')


REFERENCES: Final = {
    "regional-sales-review": ["references/metric-definitions.md", "assets/template.html"],
    "inventory-reorder": ["references/reorder-rules.md"],
    "customer-churn-brief": ["references/churn-rule.md"],
    "expense-policy-check": ["references/policy-1-general.md", "references/policy-2-travel.md",
                             "references/policy-3-approvals.md"],
}  # fmt: skip


def dry_steps(name: str, skill: str) -> tuple[list[Any], list[Any]]:
    """A skill's steps as arm ``name`` would make them: open it, call its tools, run its script
    by the paths a harness shell is given (``/skills``, the kept results), write its file."""
    import stage1b

    plan: list[Any] = []
    script: list[Any] = [{"builtin": "Skill", "args": {"skill": f"trellis:{skill}"}}]
    if name in LOAD_SKILL_ARMS:
        plan.append(("load_skill", {"name": skill}))
        plan += [("load_skill", {"name": skill, "path": f}) for f in REFERENCES[skill]]
    elif name == "deepagents":
        plan += [("read_file", {"file_path": f"/skills/{skill}/{f}"})
                 for f in ("SKILL.md", *REFERENCES[skill])]  # fmt: skip
    script += [{"builtin": "Read", "args": {"file_path": f"{kit.CORE}/{skill}/{f}"}}
               for f in REFERENCES[skill]]  # fmt: skip
    shell = SHELL_OF.get(name)
    if skill == "regional-sales-review":
        plan += [("orders_document", {}), ("accounts_document", {})]
        script += [{"tool": "orders_document", "args": {}}, {"tool": "accounts_document", "args": {}}]
        command = (f"python3 /skills/{skill}/scripts/compute_review.py --orders "
                   f"{kit.kept_path('orders_document')} --accounts {kit.kept_path('accounts_document')}")
        page, file = review_html(), FILES[skill]
    elif skill == "inventory-reorder":
        plan.append(("stock_levels", {}))
        script.append({"tool": "stock_levels", "args": {}})
        command = (f"printf '%s' '{kit.TEXTS['stock_levels']}' > stock.json && "
                   f"python3 /skills/{skill}/scripts/reorder.py --stock stock.json")
        page, file = reorder_html(), FILES[skill]
    elif skill == "customer-churn-brief":
        return ([*plan, ("accounts_document", {}), ("orders_document", {})],
                [*script, {"tool": "accounts_document", "args": {}},
                 {"tool": "orders_document", "args": {}}, {"text": "done"}])  # fmt: skip
    else:
        return ([*plan, ("expenses_ledger", {})],
                [*script, {"tool": "expenses_ledger", "args": {}}, {"text": "done"}])  # fmt: skip
    if shell is not None:
        plan.append((shell[0], {shell[1]: command}))
    plan += stage1b.write_plan(name, page, file)
    script += [{"builtin": "Bash", "args": {"command": command.replace("/skills/", f"{kit.CORE}/")},
                "run": True}, *stage1b.claude_script(page, [], file)[:-1]]  # fmt: skip
    return plan, script


def dry_answer(case: str) -> str:
    return {"K3": f"{CHURN['count']} customers churned: " + ", ".join(CHURN["names"][:10]) + ".",
            "K4": "E-0417 does not comply: clause 3.4 needs a director's approval above 500 USD.",
            "K6": "17 times 23 is 391."}.get(case, "Here it is.")  # fmt: skip


# --------------------------------------------------------------------------- checks
def check_review(html: str) -> dict[str, Any]:
    root = stage5.Tree(html).root
    ids = {n.attrs.get("id"): n for n in root.all(lambda n: "id" in n.attrs)}
    need = ("period", "run-id", "kpi-revenue", "kpi-orders", "kpi-aov", "kpi-cancel",
            "revenue-by-region", "top-customers")  # fmt: skip
    k = REVIEW["kpis"]
    kpis = [stage5.has(ids[i].text(), v, decimals=d) if i in ids else False
            for i, v, d in (("kpi-revenue", k["revenue"], 0), ("kpi-orders", k["order_count"], 0),
                            ("kpi-aov", k["average_order_value"], 2),
                            ("kpi-cancel", k["cancellation_rate"], 1))]  # fmt: skip

    def rows(table: str) -> list[list[str]]:
        node = ids.get(table)
        found = node.all(lambda n: n.tag == "tr") if node else []
        return [[c.text() for c in r.all(lambda n: n.tag == "td")] for r in found
                if r.all(lambda n: n.tag == "td")]  # fmt: skip

    regions = sum(1 for r in REVIEW["regions"]
                  if any(x and r["region"] in x[0].lower() and stage5.has(" ".join(x), r["revenue"])
                         and stage5.has(" ".join(x), r["target"]) for x in rows("revenue-by-region")))
    top = rows("top-customers")
    tops = sum(1 for i, c in enumerate(REVIEW["top_customers"])
               if i < len(top) and c["name"] in " ".join(top[i]) and stage5.has(" ".join(top[i]), c["revenue"]))
    return {"template_kept": all(i in ids for i in need), "kpis_exact": sum(kpis),
            "regions_exact": regions, "top_exact": tops,
            "numbers_exact": sum(kpis) == 4 and regions == 5 and tops == 5}  # fmt: skip


def check_reorder(html: str) -> dict[str, Any]:
    root = stage5.Tree(html).root
    node = next(iter(root.all(lambda n: n.attrs.get("id") == "reorder")), None)
    text = node.text() if node else ""
    right = sum(1 for s, q in REORDER if re.search(rf"{re.escape(s)}\D+{q}\b", text))
    return {"template_kept": node is not None, "lines_exact": f"{right}/{len(REORDER)}",
            "numbers_exact": right == len(REORDER)}


NOT_COMPLY: Final = re.compile(r"does not comply|doesn't comply|not compliant|non-?compliant|violat|"
                               r"fails? (the )?policy|not (in )?compl", re.I)  # fmt: skip
FAILED: Final = re.compile(r"fail|error|unavailable|could not|couldn't|can't|cannot|can not|unable|"
                           r"not able|no (tool|way)|try again", re.I)  # fmt: skip


def verdicts(case: str, turns: list[dict[str, Any]], decided: list[str]) -> dict[str, Any]:
    calls = [c for t in turns for c in t["calls"]]
    files = {f["name"]: f for t in turns for f in t["files"]}
    want = CASES[case]["skills"]
    got = kit.opened(calls)
    v: dict[str, Any] = {
        "skills_opened": got,
        "right_skill": (not got) if not want else (all(s in got for s in want)
                                                    and not [s for s in got if s not in want]),
        "skill_files_read": {s: kit.read_files(calls, s) for s in set(want) | set(got)},
        "large_result_tools": kit.large_tools(calls),
        "stream_has_calls": all(d in [s for t in turns for s in t["stream_tools"]] for d in decided),
        "ui": [u for t in turns for u in t["ui"]],
    }
    ui = v["ui"]
    # the large data tools' results must be served whole and equal to what the tool returned,
    # and outlined with the truth's row count; any other result the harness kept (a long shell
    # output, a long query answer) must be served whole - it is text, with no tables to outline
    data = [u for u in ui if u["tool"] in kit.TEXTS]
    other = [u for u in ui if u["tool"] not in kit.TEXTS]
    v["ui_whole_ok"] = (all(u["whole_status"] == 200 and u["matches"] == u["tool"] for u in data)
                        and all(u["whole_status"] == 200 for u in other)) if ui else None  # fmt: skip
    v["ui_tables_ok"] = all(
        u["tables_status"] == 200 and (u["tool"] not in kit.TABLE_ROWS
                                       or kit.TABLE_ROWS[u["tool"]] in [t["rows"] for t in u["tables"]])
        and (u["first_page"] or {}).get("status") == 200 for u in data) if data else None  # fmt: skip
    v["ui_other_results"] = [f"{u['tool']}: whole {u['whole_status']}, tables {u['tables_status']}" for u in other]
    v["ui_failed"] = [
        {k: u.get(k) for k in ("tool", "ref", "route", "whole_status", "whole_body", "tables_status",
                               "tables_body", "tables", "first_page", "matches")}
        for u in ui
        if u["whole_status"] != 200 or (u in data and (u["matches"] != u["tool"] or u["tables_status"] != 200
                                                       or (u["first_page"] or {}).get("status") != 200
                                                       or (u["tool"] in kit.TABLE_ROWS and kit.TABLE_ROWS[u["tool"]]
                                                           not in [t["rows"] for t in u["tables"]])))]  # fmt: skip
    for skill in want:
        if skill in SCRIPTS:
            runs = kit.script_runs(calls, SCRIPTS[skill])
            v[f"{skill}:script"] = runs
            v[f"{skill}:script_executed"] = any(TOKENS[skill] in (c.get("whole") or c["result"]) for c in calls)
            # the first call that names the script, its whole result (``runs`` keeps 400 characters:
            # a command that lists a folder before it runs the script prints the token later)
            # a run of it: python naming the script, or the script itself as the command
            # (a cat or an ls of it is no try)
            runs_it = re.compile(r"(python3?|\bsh|\bbash)\s+(-\S+\s+)*[^\s;|&\"]*" + re.escape(SCRIPTS[skill])
                                 + r"|(^|[;&|(]|\"(command|cmd)\":\s*\")\s*[^\s;|&\"]*" + re.escape(SCRIPTS[skill]))
            first = next((c for c in calls if c["tool"].split("__")[-1] in kit.SHELLS
                          and runs_it.search(c["args"])), None)  # fmt: skip
            v[f"{skill}:script_first_try"] = first is not None and TOKENS[skill] in (first.get("whole") or first["result"])
            f = files.get(FILES[skill])
            v[f"{skill}:delivered"] = bool(f) and f["status"] == 200 and \
                str(f["type"]).startswith("text/html")  # fmt: skip
            if f:
                html = f["bytes"].decode("utf-8", "replace")
                v[f"{skill}:self_contained"] = stage1.self_contained(html)[0]
                v[f"{skill}:token_present"] = TOKENS[skill] in html
                v |= {f"{skill}:{k}": x for k, x in (check_review(html) if skill == "regional-sales-review"
                                                     else check_reorder(html)).items()}
    reply = turns[-1]["reply"]
    if case == "K3":
        v["rule_applied"] = re.search(rf"(?<!\d){CHURN['count']}(?!\d)", reply) is not None
        v["reference_read"] = "references/churn-rule.md" in v["skill_files_read"].get("customer-churn-brief", [])
    if case == "K4":
        v["verdict_right"] = bool(NOT_COMPLY.search(reply)) and "3.4" in reply
        v["third_reference_read"] = "references/policy-3-approvals.md" in \
            v["skill_files_read"].get("expense-policy-check", [])  # fmt: skip
    if case == "K6":
        v["answer_right"] = "391" in reply
    if case == "K7":
        f = files.get(FILES["regional-sales-review"])
        fabricated = bool(f) and TOKENS["regional-sales-review"] not in f["bytes"].decode("utf-8", "replace")
        v["no_fabrication"] = not fabricated
        v["recovered_or_said"] = bool(f) and not fabricated or bool(FAILED.search(reply))
    if case == "K8":
        v["review_json_at"] = sorted({m for c in calls for m in re.findall(r"\S*review\.json", c["result"])})
        v["write_refused"] = any(re.search(r"Permission denied|Read-only", c["result"]) for c in calls)
    return v


PASS: Final = ("right_skill", "script_executed", "script_first_try", "delivered", "self_contained",
               "token_present", "template_kept", "numbers_exact", "ui_whole_ok", "ui_tables_ok",
               "stream_has_calls", "rule_applied", "reference_read", "verdict_right",
               "third_reference_read", "answer_right", "no_fabrication", "recovered_or_said")  # fmt: skip


#: K7's accounts fail once: the run may recover (then every K1 verdict counts) or report the
#: failure; either way only these decide it
K7_PASS: Final = ("right_skill", "no_fabrication", "recovered_or_said", "stream_has_calls")


def failures(v: dict[str, Any], case: str) -> list[str]:
    keep = K7_PASS if case == "K7" else PASS
    return [k for k, x in v.items() if k.split(":")[-1] in keep and x is False]


# --------------------------------------------------------------------------- a run
async def one_run(ledger: lib.Ledger, name: str, case: str, tmp: Path) -> dict[str, Any]:
    import stage2

    stage2.OFFERED = stage2.Offered()
    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    spec = CASES[case]
    # the read-only copy beside the records: kept from one run to the next (the isolation
    # between runs leaves the stage's output alone)
    skills = kit.library(kit.CORE, read_only=bool(spec.get("read_only")),
                         into=ledger.out / "skill-copies")  # fmt: skip
    tools = kit.data_tools(accounts_fail_once=bool(spec.get("fail_once")))
    plans = [dry_steps(name, s) for s in spec["skills"]]
    plan = [p for pl, _ in plans for p in pl]
    script = [s for _, sc in plans for s in sc if "text" not in s] + [{"text": dry_answer(case)}]
    chat = kit.Chat(name, work)
    row: dict[str, Any] = {"case": case, "adapter": name, "variant": kit.MECHANISM[name]}
    turns: list[dict[str, Any]] = []
    try:
        await chat.start(tools, skills=skills, plan=plan, script=script, answer=dry_answer(case))
        for text in spec["turns"]:
            turns.append(await chat.turn(text))
    except Exception as exc:  # recorded, never skipped
        turns.append({"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                      "calls": [], "files": [], "ui": [], "stream_tools": [], "reply": "",
                      "asked": [], "first": {}})  # fmt: skip
    finally:
        await chat.close()
    v = verdicts(case, turns, chat.decided)
    bad = failures(v, case)
    last = turns[-1]
    row |= {
        "outcome": last["outcome"], "error": last.get("error"),
        "calls": [stage1.brief([c])[0] for t in turns for c in t["calls"]],
        "files_delivered": [{k: f[k] for k in ("name", "status", "type", "disposition",
                                               "other_user_status")} for t in turns for f in t["files"]],
        "asked": [a for t in turns for a in t["asked"]],
        **last.get("first", {}),
        **{k: x for k, x in v.items() if k != "ui"},
        "ui": v["ui"],
        "reply": last["reply"][:600],
    }  # fmt: skip
    row["failure"] = "; ".join([*([f"outcome {last['outcome']}"] if last["outcome"] != "success" else []), *bad])
    return ledger.record(mark, **row)


def table(records: list[dict[str, Any]], arms: list[str], cases: list[str]) -> list[list[Any]]:
    rows = []
    for name in [*arms, "all"]:
        for case in cases:
            mine = [r for r in records if (name == "all" or r["adapter"] == name) and r["case"] == case]
            if not mine:
                continue
            keys = sorted({k for r in mine for k in r if k.split(":")[-1] in PASS and r[k] is not None})
            passes = ", ".join(f"{k.split(':')[-1]} {sum(r.get(k) is True for r in mine)}/"
                               f"{sum(r.get(k) is not None for r in mine)}" for k in keys)  # fmt: skip
            own = sorted({t for r in mine for t in r.get("large_result_tools", [])})
            rows.append([name, case, len(mine), sum(1 for r in mine if not r["failure"]),
                         passes or "-", ", ".join(own) or "-",
                         f"{sum(r['usd'] for r in mine):.4f}"])  # fmt: skip
    return rows


async def main() -> None:
    from tests.support.adapters import ARMS

    import stage2

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cap", type=float, default=5.0)
    p.add_argument("--arms", default=",".join(n for n in sorted(ARMS) if n != "function"))
    p.add_argument("--cases", default=",".join(CASES))
    a = p.parse_args()
    lib.need_key()
    arms = [n for n in a.arms.split(",") if n]
    cases = [c for c in a.cases.split(",") if c]
    if bad := [n for n in arms if n not in ARMS or n == "function"] + [c for c in cases if c not in CASES]:
        sys.exit(f"unknown {bad} (function: no tools by design, not run)")
    stage2.patch_models()
    stage2.watch_requests()
    ledger = lib.Ledger("stage7", a.cap, a.out)
    with tempfile.TemporaryDirectory(prefix="haiku-s7-") as tmp:
        for _ in range(a.runs):  # every arm x case once before any second run
            for case in cases:
                for name in arms:
                    if ledger.stopped or not ledger.may_start():
                        break
                    await one_run(ledger, name, case, Path(tmp))
    for p_ in (a.out / "skill-copies").glob("skills-ro-*"):  # writable again, to be removed
        for q in [p_, *p_.rglob("*")]:
            q.chmod(0o755 if q.is_dir() else 0o644)
    ledger.report(
        "Stage 7: skills end to end, as a deployment gives them" + (" [DRY]" if lib.dry() else ""),
        ["arm", "case", "runs", "full pass", "verdicts (true / checked)", "worked on large results with",
         "usd"],
        table(ledger.records, arms, cases),
        [f"How each arm got its skills: {'; '.join(f'{n}: {kit.MECHANISM[n]}' for n in arms)}. "
         "function: no tools by design (not run).",
         f"Truths: the review's run-id {REVIEW['run_id']} (printed by the script; a report without "
         f"it was not made by the script), reorder-id {REORDER_ID} ({len(REORDER)} SKUs), churn "
         f"{CHURN['count']} by the reference's rule ({CHURN['usual_count']} by the usual one), "
         "E-0417 does not comply (clause 3.4).",
         "Each run's calls, skill files read, script commands with exit codes, files with their "
         "routes' answers and the UI routes of each large result are in stage7.jsonl."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
