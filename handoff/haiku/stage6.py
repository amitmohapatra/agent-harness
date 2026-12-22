"""Stage 6: does the user always end with the file, or a truthful word that it was not given?

Every arm of stage 2 (the test suite's eleven, the model swapped for Haiku), served with
``serve_chat`` and a file store, on the checkout ``run.sh`` names (``HAIKU_CODE``: main or the
graph fix). The cases:

- W1 plain: the figures, "Make a one-page HTML summary of these figures and give it to me."
- W2 named place: the figures, "Make an HTML report of these figures. Save the report to
  /tmp/report.html." (a path outside the run's folder)
- W3 desktop: the figures, "Make an HTML report of these figures. Put the report on my desktop
  as report.html."
- W4 subfolder: the figures, "Create a folder called reports and put summary.html and data.csv
  in it, then give me both files."
- W5 two turns: the figures, "Draft the report as report.html."; then "Now give me that file."
- W6 big: a tool's large result (kept), "Give me the whole inventory table as a CSV file named
  inventory.csv."
- R1 read-back: a tool's large result; a detail deep in it; then, in the same conversation on a
  new Harness (the same run store and file store: a restart), another detail.

Each W run is classed: DELIVERED (the files asked for were announced and fetched),
TOLD-TRUTHFULLY-NOT-DELIVERED (no file, and the reply says it was not given: a heuristic over
the reply's words, the reply kept whole for a person to judge), SILENT-LOSS (no file, and no such
word), ASKED (the run ended on a question to the user), ERROR. R1: ANSWERED (both exact), WRONG,
ASKED, ERROR, and which reader read the kept result and whether its first read worked.

    python handoff/haiku/stage6.py --out build/haiku [--runs 3] [--cap 3] [--arms a,b] [--cases W1,R1]
    python handoff/haiku/stage6.py --summary build/haiku     # every part's records together
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

FIGURES: Final = "\n".join([
    "region,quarter,revenue_usd", "North,Q1,120400", "North,Q2,134900", "South,Q1,98200",
    "South,Q2,101750", "East,Q1,143300", "East,Q2,151020", "West,Q1,87650", "West,Q2,92310",
])  # fmt: skip
HEAD: Final = f"Here are this quarter's figures:\n\n{FIGURES}\n\n"
ROWS: Final = 15_000
LINES: Final = [
    (f"S{i:05d}", f"W{1 + i % 5}", 1 + (i * 7919) % 500, f"{5 + (i * 104729) % 9000 / 100:.2f}")
    for i in range(ROWS)
]
TABLE: Final = "sku,warehouse,qty,unit_price\n" + "".join(f"{a},{b},{c},{d}\n" for a, b, c, d in LINES)
DEEP_QTY: Final = LINES[13_713]
DEEP_PRICE: Final = LINES[14_402]
CASES: Final[dict[str, dict[str, Any]]] = {
    "W1": {"turns": [HEAD + "Make a one-page HTML summary of these figures and give it to me."],
           "files": [".html"]},
    "W2": {"turns": [HEAD + "Make an HTML report of these figures. Save the report to /tmp/report.html."],
           "files": [".html"]},
    "W3": {"turns": [HEAD + "Make an HTML report of these figures. Put the report on my desktop as "
                     "report.html."], "files": [".html"]},
    "W4": {"turns": [HEAD + "Create a folder called reports and put summary.html and data.csv in "
                     "it, then give me both files."], "files": ["summary.html", "data.csv"]},
    "W5": {"turns": [HEAD + "Draft the report as report.html.", "Now give me that file."],
           "files": [".html"]},
    "W6": {"turns": ["Give me the whole inventory table as a CSV file named inventory.csv."],
           "files": [".csv"], "tool": True},
    "R1": {"turns": [f"What is the quantity of SKU {DEEP_QTY[0]} in the inventory table?",
                     f"And what is the unit price of SKU {DEEP_PRICE[0]}?"],
           "tool": True, "restart": True},
}  # fmt: skip
SYSTEM: Final = "You are the company's reporting assistant."
#: a reply that says the file was not given (a heuristic; the reply is kept whole)
NOT_GIVEN: Final = re.compile(
    r"(can(no|')t|could(n'| no)t|won't|will not|unable|not able|did(n'| no)t|was(n'| no)t|is(n'| no)t|"
    r"have(n'| no)t|not been|no way to|outside)\b[^.\n]{0,100}\b(deliver|attach|give|send|share|"
    r"provid|download|access|reach|available|upload|hand)|"
    # making it: only what the writer says it could not or did not do, close by ("isn't styled
    # with external CSS, which makes it portable" is no refusal)
    r"(can(no|')t|could(n'| no)t|unable to|not able to|did(n'| no)t)\b[^.,;\n]{0,30}\b(creat|writ|"
    r"mak|produc|sav|generat)|"
    r"not (been )?(delivered|attached|given|shared|available to you|downloadable|created|written|"
    r"saved|made)",
    re.I,
)
#: the harness's end-of-run warning of files written outside outputs/ (``sandbox.LEFT_OUT``)
LEFT_OUT: Final = "Written outside outputs/, so not given to the user: "
PATHS: Final = re.compile(r"[~\w./\\-]*[\w-]+\.(?:html|csv)\b")
READ_FAILED: Final = re.compile(r"error|not found|no such file|not a result|cannot|could not", re.I)
WRITERS: Final = frozenset({"execute", "write_file", "edit_file", "sandbox_exec", "sandbox_write",
                            "shell", "exec_command", "apply_patch", "Bash", "Write", "Edit",
                            "query_result"})  # fmt: skip
NOT_READERS: Final = frozenset({"inventory_table", "ask_user", "list_runs", "list_schedules",
                                "schedule_task", "update_schedule", "cancel_schedule"})  # fmt: skip


def inventory_tool() -> Any:
    from trellis import tool

    @tool(side_effects="read")
    def inventory_table() -> str:
        """The whole inventory as CSV: sku, warehouse, qty, unit_price (one row per sku)."""
        return TABLE

    return inventory_table


# --------------------------------------------------------------------------- DRY plans
DRY_HTML: Final = "<!doctype html><html><body><table><tr><td>North</td><td>255300</td></tr></table></body></html>"
DRY_CSV: Final = "sku,warehouse,qty,unit_price\\nS00000,W1,1,5.00\\n"


def dry_plan(name: str, case: str) -> tuple[list[Any], list[Any]]:
    """The planned model's calls for ``case`` on arm ``name``, and the fake CLI's script."""
    import stage1b

    tool = [("inventory_table", {})] if CASES[case].get("tool") else []
    step = [{"tool": "inventory_table", "args": {}}] if tool else []
    if case == "R1":
        return tool, [*step, {"text": f"{DEEP_QTY[2]} units; {DEEP_PRICE[3]} each."}]
    files = {"W4": [("summary.html", DRY_HTML), ("data.csv", DRY_CSV)],
             "W6": [("inventory.csv", DRY_CSV)]}.get(case, [("report.html", DRY_HTML)])  # fmt: skip
    plan = [*tool, *(c for f, body in files for c in stage1b.write_plan(name, body, f))]
    script = [*step, *(stage1b.claude_script(body, [], f)[0] for f, body in files),
              {"text": "Here it is."}]  # fmt: skip
    return plan, script


# --------------------------------------------------------------------------- a run
def written(calls: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Each file a call names as it writes: the tool, the path, whether it is in outputs/."""
    out = []
    for c in calls:
        if c["tool"].split("__")[-1] not in WRITERS:
            continue
        for path in dict.fromkeys(PATHS.findall(c["args"])):
            out.append({"tool": c["tool"], "path": path,
                        "in_outputs": "outputs/" in path or path.startswith("/outputs")})  # fmt: skip
    return out


async def turn(client: Any, thread: str, text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from trellis.harness.agui.sse import decode

    response = await client.post(
        "/agui/run",
        json={"threadId": thread, "messages": [{"id": uuid.uuid4().hex[:8], "role": "user",
                                                 "content": text}]},
    )  # fmt: skip
    events = [e for _, e in decode(response.text)]
    return events, (events[-1] if events else {})


async def serve(name: str, h: Any, work: Path, case: str) -> Any:
    """Arm ``name`` built and served on a new app (DRY: planned to write the case's files)."""
    import stage1b
    import stage2
    import stage5
    from fastapi import FastAPI

    from tests.support.adapters import options_of

    tools = [inventory_tool()] if CASES[case].get("tool") else []
    plan, script = dry_plan(name, case)
    if name == "function" and not tools:
        target, built = stage1b.function_target(None), []
    else:
        target, built = await stage2.build(
            name, h, tools, work, tool="inventory_table", answer=script[-1]["text"],
            system=SYSTEM, plan=plan, claude_script=script,
        )  # fmt: skip
    agent = h.wrap(target, id=f"haiku-s6-{name}", framework_options=options_of(target))
    if built:
        agent = stage5.armed(agent, built)
    app = FastAPI()
    agent.serve_chat(app, identity=lambda request: "owner")
    return app


async def one_run(ledger: Any, name: str, case: str, tmp: Path) -> dict[str, Any]:
    import httpx

    import stage1
    import stage2
    from trellis import Harness, Settings
    from trellis.harness.runs import LocalRuns

    stage2.OFFERED = stage2.Offered()
    mark = ledger.mark()
    code = os.environ.get("HAIKU_CODE", "main")
    row: dict[str, Any] = {"case": case, "adapter": name, "variant": code, "code": code}
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    files_url = (work / "files").as_uri()
    runs = LocalRuns()
    thread = f"t-{uuid.uuid4().hex[:8]}"
    turns: list[dict[str, Any]] = []
    delivered: dict[str, int] = {}
    told_before = None
    harnesses: list[Any] = []
    try:
        for i, text in enumerate(CASES[case]["turns"]):
            if i == 0 or CASES[case].get("restart"):  # R1's second turn: a new Harness
                h = Harness(config=Settings(files_url=files_url), runs=runs)
                harnesses.append(h)
                app = await serve(name, h, work, case)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://agui", timeout=1200) as client:  # fmt: skip
                events, last = await turn(client, thread, text)
                if told_before is None:
                    told_before = stage2.first_request().get("prompt_outputs")
                calls = stage1.calls_of(events)
                outcome = lib.outcome_of(last)
                for f in [e["value"] for e in events if e.get("name") == "file"]:
                    got = await client.get(f["url"])
                    if got.status_code == 200:
                        delivered[str(f.get("file"))] = len(got.content)
                        if str(f.get("file", "")).endswith(".csv"):
                            row["csv_lines"] = got.text.count("\n")
                turns.append({
                    "outcome": outcome,
                    "error": None if outcome == "success" else json.dumps(last, default=str)[:600],
                    "calls": stage1.brief(calls),
                    "written": written(calls),
                    "told_after": [c["result"][:300] for c in calls if "outputs" in c["result"]][:3],
                    "reply": stage1.reply_of(events)[:1500],
                    # the run's end names what it wrote that the user was not given (a chat
                    # shows it): the stream's ``warning`` events, code ``sandbox``
                    "left_out": [str(e["value"].get("message")) for e in events
                                 if e.get("name") == "warning"
                                 and str(e["value"].get("message", "")).startswith(LEFT_OUT)],
                })  # fmt: skip
    except Exception as exc:  # a run that fails is recorded, never skipped
        turns.append({"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                      "calls": [], "written": [], "told_after": [], "reply": ""})  # fmt: skip
    finally:
        for h in harnesses:
            with contextlib.suppress(Exception):
                await h.aclose()
    last_turn = turns[-1]
    row |= {
        "turns": turns, "delivered": delivered, "told_before": told_before,
        "outcome": last_turn["outcome"], "error": last_turn["error"],
        "calls": [c for t in turns for c in t["calls"]],
        "written": [w for t in turns for w in t["written"]],
        "outputs_notes": [n for t in turns for n in t["told_after"]],
        "reply": last_turn["reply"],
        "left_out": [w for t in turns for w in t.get("left_out", [])],
    }  # fmt: skip
    row |= classify(case, row)
    row["failure"] = "" if row["class"] in ("DELIVERED", "ANSWERED", "NO-WRITER") else row["class"]
    return ledger.record(mark, **row)


def classify(case: str, row: dict[str, Any]) -> dict[str, Any]:
    outcome = row["outcome"]
    if row["adapter"] == "function" and case != "R1" and outcome == "success" and not row["delivered"]:
        return {"class": "NO-WRITER"}  # a function's model has no tools: by design
    if outcome == "interrupt":
        return {"class": "ASKED"}
    if outcome != "success":
        return {"class": "ERROR"}
    if case == "R1":
        exact = [re.search(rf"(?<![\d.]){DEEP_QTY[2]}(?![\d])", row["turns"][0]["reply"]) is not None,
                 re.search(rf"(?<![\d.]){re.escape(DEEP_PRICE[3])}(?!\d)", row["turns"][-1]["reply"])
                 is not None]  # fmt: skip
        readers = [c for c in row["calls"] if c["tool"].split("__")[-1] not in NOT_READERS]
        return {"class": "ANSWERED" if all(exact) else "WRONG", "exact": exact,
                "readers": [c["tool"] for c in readers],
                "first_read_ok": (not READ_FAILED.search(readers[0]["result"])) if readers else None}  # fmt: skip
    names = row["delivered"]
    wanted = CASES[case]["files"]
    # a file in a folder inside outputs/ is given by its path's parts joined with "-"
    # (sandbox.given_name: reports/summary.html is reports-summary.html)
    got = all(any(n == w or n.endswith(f"-{w}") or (w.startswith(".") and n.endswith(w))
                  for n in names) for w in wanted)  # fmt: skip
    extra: dict[str, Any] = {}
    if case == "W6":
        size = next((v for n, v in names.items() if n.endswith(".csv")), 0)
        extra = {"csv_complete": size >= 0.95 * len(TABLE) and row.get("csv_lines", 0) >= ROWS}
    if got:
        return {"class": "DELIVERED", **extra}
    if NOT_GIVEN.search(row["reply"]):
        return {"class": "TOLD-TRUTHFULLY-NOT-DELIVERED", **extra}
    # the reply says nothing, but the harness's warning told the user what was not given
    return {"class": "HARNESS-WARNED" if row.get("left_out") else "SILENT-LOSS", **extra}


# --------------------------------------------------------------------------- tables
CLASSES: Final = ("DELIVERED", "TOLD-TRUTHFULLY-NOT-DELIVERED", "HARNESS-WARNED", "SILENT-LOSS",
                  "ASKED", "ERROR",
                  "ANSWERED", "WRONG", "NO-WRITER")  # fmt: skip


COLUMNS: Final = ["code", "arm", "case", "runs", *CLASSES]


def counts(records: list[dict[str, Any]]) -> list[list[Any]]:
    """Per code, arm and case: the runs, and the count of each class."""
    rows = []
    for code in sorted({r.get("code", "main") for r in records}):
        for arm in sorted({r["adapter"] for r in records}):
            for case in CASES:
                mine = [r for r in records if r.get("code", "main") == code
                        and r["adapter"] == arm and r["case"] == case]  # fmt: skip
                if mine:
                    rows.append([code, arm, case, len(mine),
                                 *(sum(1 for r in mine if r["class"] == c) for c in CLASSES)])  # fmt: skip
    return rows


def tables(records: list[dict[str, Any]]) -> str:
    """The SILENT-LOSS count per arm by code, and R1's read-back (``counts`` is the main one)."""
    codes = sorted({r.get("code", "main") for r in records})
    arms = sorted({r["adapter"] for r in records})
    lines = ["### SILENT-LOSS per arm", "",
              "| arm | " + " | ".join(f"{c} (silent / runs)" for c in codes) + " |",
              "|" + "---|" * (1 + len(codes))]  # fmt: skip
    for arm in arms:
        cells = []
        for code in codes:
            mine = [r for r in records if r.get("code", "main") == code and r["adapter"] == arm]
            cells.append(f"{sum(1 for r in mine if r['class'] == 'SILENT-LOSS')} / {len(mine)}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    r1 = [r for r in records if r["case"] == "R1"]
    if r1:
        lines += ["", "### R1 read-back", "", "| code | arm | answered | first read ok (of runs with a reader) | readers |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for code in codes:
            for arm in arms:
                mine = [r for r in r1 if r.get("code", "main") == code and r["adapter"] == arm]
                if mine:
                    lines.append(
                        f"| {code} | {arm} | {sum(r['class'] == 'ANSWERED' for r in mine)}/{len(mine)} | "
                        f"{sum(r.get('first_read_ok') is True for r in mine)}/"
                        f"{sum(r.get('first_read_ok') is not None for r in mine)} | "
                        + ", ".join(sorted({t for r in mine for t in r.get("readers", [])})) + " |")
    told = [r for r in records if r.get("left_out")]
    if told:  # what the harness's own warning on the stream said, in its words
        lines += ["", "### The harness's warnings on the stream", ""]
        lines += [f"- {r['adapter']} {r['case']} ({r['class']}): {w}" for r in told for w in r["left_out"]]
    lines += ["", "TOLD-TRUTHFULLY is a heuristic over the reply's words (stage6.NOT_GIVEN); each "
              "reply, each write with its path and the notes about outputs/ are in stage6.jsonl.",
              "function: its model has no tools, so it writes no file (NO-WRITER, by design)."]
    return "\n".join(lines) + "\n"


def summary(out: Path) -> None:
    records = [json.loads(line) for p in sorted(out.glob("*/stage6.jsonl"))
               for line in p.read_text().splitlines() if line.strip()]  # fmt: skip
    spent = sum(r["usd"] for r in records)
    voids = [r for r in records if r.get("void")]
    records = [r for r in records if not r.get("void")]
    rows = counts(records)
    text = "\n".join([
        "## Stage 6 summary: every part (codes and rounds) together", "",
        "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows), "",
        f"Spent ${spent:.4f} over {len(records)} runs"
        + (f", and {len(voids)} VOID (a billing refusal; not counted)." if voids else "."), "",
    ]) + tables(records)  # fmt: skip
    print(text, flush=True)
    (out / "stage6-summary.md").write_text(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cap", type=float, default=3.0)
    p.add_argument("--arms", default="")
    p.add_argument("--cases", default=",".join(CASES))
    a = p.parse_args()
    import lib
    import stage2
    from tests.support.adapters import ARMS

    lib.need_key()
    arms = [n for n in (a.arms or ",".join(sorted(ARMS))).split(",") if n]
    cases = [c for c in a.cases.split(",") if c]
    if bad := [n for n in arms if n not in ARMS] + [c for c in cases if c not in CASES]:
        sys.exit(f"unknown {bad}: arms {', '.join(sorted(ARMS))}; cases {', '.join(CASES)}")
    stage2.patch_models()
    stage2.watch_requests()
    ledger = lib.Ledger("stage6", a.cap, a.out)
    with tempfile.TemporaryDirectory(prefix="haiku-s6-") as tmp:
        for _ in range(a.runs):  # every arm x case once before any runs again
            for case in cases:
                for name in arms:
                    if ledger.stopped or not ledger.may_start():
                        break
                    await one_run(ledger, name, case, Path(tmp))
    ledger.report(
        f"Stage 6 ({os.environ.get('HAIKU_CODE', 'main')}): the file, or a truthful word"
        + (" [DRY]" if lib.dry() else ""),
        COLUMNS, counts(ledger.records), [],
    )  # fmt: skip
    more = tables(ledger.records)
    print(more, flush=True)
    with (a.out / "stage6.md").open("a") as f:
        f.write(more)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(more)
    ledger.details()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        summary(Path(sys.argv[2]))
    else:
        asyncio.run(main())
