"""The trigger's jobs in one place.

    python3 index.py job <out> <stage> <args>   -> <out>/summary.json: what this job's records say
    python3 index.py all <artifacts> <jobs.json> -> one table (stage | args | job | conclusion |
                                                     spend | pass/total | rate-limit retries)

A record passes when it names no failure (``failure`` empty); stage 4's rows say ``passed``. A run
a billing refusal cut (``void``) is in neither number: it is counted apart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def job(out: Path, stage: str, args: str) -> None:
    rows = []
    # the stage's own records (stage<N>.jsonl), not the files its runners write beside them
    # (stage 4's stage4-runs/*/run.jsonl: counted, they doubled its rows and its spend)
    for p in sorted(out.rglob("stage*.jsonl")):
        rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    usd = round(sum(float(r.get("usd") or 0) for r in rows), 4)
    void = sum(1 for r in rows if r.get("void"))
    rows = [r for r in rows if not r.get("void")]
    passed = sum(1 for r in rows if (not r["failure"] if "failure" in r else r.get("passed") is True))
    summary = {"stage": stage, "args": args, "usd": usd,
               "passed": passed, "total": len(rows), "void": void,
               "rate_retries": sum(int(r.get("rate_retries") or 0) for r in rows),
               "rate_limited": sum(1 for r in rows if r.get("rate_limited"))}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary))
    print(json.dumps(summary))


def index(artifacts: Path, jobs_file: Path) -> None:
    jobs = json.loads(jobs_file.read_text()).get("jobs", [])
    by_number = {}
    for j in jobs:  # a stage job is named "s<i> stage <id> ..."
        name = j.get("name", "")
        if name.startswith("s") and name[1:].split(" ", 1)[0].isdigit():
            by_number[int(name[1:].split(" ", 1)[0])] = j
    lines = ["## Haiku: every job of this trigger", "",
             "| # | stage | args | job | conclusion | spend USD | pass/total | rate-limit retries (runs hit) |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    total_usd, done = 0.0, set()
    for path in sorted(artifacts.glob("haiku-*")):
        number = int(path.name.split("-")[1]) if path.name.split("-")[1].isdigit() else 0
        found = next(path.rglob("summary.json"), None)
        s = json.loads(found.read_text()) if found else {}
        j = by_number.get(number, {})
        done.add(number)
        total_usd += float(s.get("usd") or 0)
        lines.append(f"| {number} | {s.get('stage', '?')} | {s.get('args') or '-'} | {j.get('id', '?')} | "
                     f"{j.get('conclusion') or j.get('status') or '?'} | {s.get('usd', '?')} | "
                     f"{s.get('passed', '?')}/{s.get('total', '?')}"
                     f"{' + ' + str(s['void']) + ' VOID (billing)' if s.get('void') else ''} | "
                     f"{s.get('rate_retries', 0)} ({s.get('rate_limited', 0)}) |")  # fmt: skip
    for number, j in sorted(by_number.items()):
        if number not in done:  # a job that left no artifact
            lines.append(f"| {number} | {j.get('name', '?')} | | {j.get('id')} | "
                         f"{j.get('conclusion') or j.get('status')} | - | no records | - |")  # fmt: skip
    lines += ["", f"Spent in all: ${total_usd:.4f}"]
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "job":
        job(Path(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
    else:
        index(Path(sys.argv[2]), Path(sys.argv[3]))
