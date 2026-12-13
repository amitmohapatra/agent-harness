"""The case list and the cap left for a launcher that runs one process per case (the claude and
kimi arms: each case starts with empty CLI folders at the same path, the last case's moved to
$R/cases/<id> (common.sh drive); complex.work_folder is one folder per process,
complex.py:5038-5049).

usage: percase.py todo <suite> <arm> <cases> <out folder> [runner flags]
                                                            the arm's case ids not yet in
                                                            <out>/run.jsonl, one a line; with
                                                            complex's --rerun-provider-failed or
                                                            --rerun-failed, the ones it reruns
       percase.py left <suite> <cap> <out folder>          the cap to give the next process;
                                                            exit 3 when none is left
The ids are accept.expected's (the ones accept.py counts), so a launch and its check agree.
No key, no network. Reads CHECKOUT's cases (default /home/user/wt-skills).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accept  # noqa: E402  (puts CHECKOUT on sys.path)


def _rows(folder: str) -> list[dict]:
    return accept.lines(os.path.join(folder, "run.jsonl"))


def todo(suite: str, arm: str, cases: str, folder: str, *flags: str) -> list[str]:
    cases = "" if cases == "-" else cases
    if suite == "schedules" and not cases:
        cases = open(os.path.join(accept.A, "bin", "schedules_off_cases.txt")).read().strip()
    adapter, variant = accept.ARMS.get(arm, (arm, "main"))
    rows = _rows(folder)
    done = {r.get("case") for r in rows}
    want = accept.expected(suite, adapter, variant, cases)
    if suite == "complex" and {"--rerun-provider-failed", "--rerun-failed"} & set(flags):
        from benchmark.cost import complex as cx  # the cases complex.bench reruns (its own test)
        if "--rerun-provider-failed" in flags:
            again = {r["case"] for r in rows if any(cx.provider_failed(t) for t in r.get("turns", []))
                     and r.get("attempt", 1) < cx.MOST_ATTEMPTS}
        else:
            again = {r["case"] for r in rows if cx.failed(r)}
        return [c for c in want if c in again or c not in done]
    return [c for c in want if c not in done]


def left(suite: str, cap: float, folder: str) -> float:
    """complex counts every earlier row's spend against its own --max-usd when it resumes
    (complex.py, bench: Spend(usd=sum of rows)): it is given the whole cap. The other suites
    start from nothing each process: they are given what the earlier cases left."""
    if suite == "complex":
        report = os.path.join(folder, "run.json")
        if os.path.exists(report):
            ran = json.load(open(report))  # cut by a cap at least this one: none is left
            if "spend cap" in str(ran.get("stopped") or "") and float(ran.get("max_usd") or 0) >= cap:
                return 0.0
        return cap
    return round(cap - sum(float(r.get("usd") or 0) for r in _rows(folder)), 6)


def main() -> int:
    what, *rest = sys.argv[1:]
    if what == "todo":
        print("\n".join(todo(*rest)))
        return 0
    if what == "left":
        suite, cap, folder = rest
        value = left(suite, float(cap), folder)
        print(f"{value:.6f}")
        return 0 if value > 0 else 3
    raise SystemExit(f"unknown {what!r}: todo or left")


if __name__ == "__main__":
    raise SystemExit(main())
