"""Stage 4: a regression slice of main against round r10, per case.

r10 ran the repository's own runners (``python -m benchmark.cost.<suite>``) on every arm at
b4f6dc79, launched by the a2a scripts (``run_<suite>.sh``: the flags below are theirs; Claude
and Kimi one process per case, each with fresh folders). Its per-case results are
``rep-final/questions.jsonl``; ``stage4_cases.json`` holds the 20 cases chosen from it
(``stage4_select.py``: 5 skills, 5 asking, 5 schedules, 5 large-data, each passed in r10 on
every arm that ran it) and each arm's r10 result for them. This stage runs those cases once
each on each arm, with the same runner and flags, and compares per case:
``r10 pass -> now fail`` is a regression to look into (the model is not deterministic: one run
each says where to look, not that the harness regressed).

    python handoff/haiku/stage4.py --out build/haiku [--cap 4] [--arms react,claude]

``DRY=1``: the runners against ``fake_endpoint.py`` (every reply "dry run"; ``--scripted`` for the
complex suite where it has one); Claude is not rehearsed (its runners start the bundled CLI).
"""

from __future__ import annotations

import argparse
import json
import re
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

HERE: Final = Path(__file__).resolve().parent
#: arm -> (--adapter, --variant), as common.sh arm_of
ARMS: Final = {
    "react": ("react", "main"), "react-deep": ("react", "deep"), "langgraph": ("langgraph", "main"),
    "graph": ("graph", "main"), "deepagents": ("deepagents", "main"), "openai": ("openai", "main"),
    "openai-sandbox": ("openai", "sandbox-agent"), "claude": ("claude", "main"),
    "kimi": ("kimi", "main"),
}  # fmt: skip
SUITES: Final = ("skills", "asking", "schedules", "complex")


def flags(suite: str, r10_process: str) -> list[str]:
    """The flags r10's launcher gave the runner (run_<suite>.sh, queue12.sh)."""
    return {
        "skills": [],
        "asking": ["--memory", "off", "--tag", "haiku-s4"],
        "schedules": ["--repeats", "1"],
        "complex": ["--history", "thread", "--max-steps", "60" if r10_process == "st" else "12"],
    }[suite]


def passed(suite: str, row: dict[str, Any]) -> bool | None:
    if suite != "complex":
        return row.get("passed")
    turns = row.get("turns") or []  # as r10's report scored a turn: its score's ``correct``
    return bool(turns) and all((t.get("score") or {}).get("correct") is True for t in turns)


def env_for(adapter: str, root: Path, endpoint: str | None) -> dict[str, str]:
    """common.sh private_dirs and route_env: private HOME and XDG folders, the CLIs' folders
    outside any git checkout, and the route to Anthropic's own API (the key from the
    environment, never written anywhere)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "ANTHROPIC_"))}
    for d in ("home", "xdg-data", "xdg-state", "xdg-config", "xdg-cache", "tmp", "claude", "kimi"):
        (root / d).mkdir(parents=True, exist_ok=True)
    env |= {
        "HOME": str(root / "home"), "XDG_DATA_HOME": str(root / "xdg-data"),
        "XDG_STATE_HOME": str(root / "xdg-state"), "XDG_CONFIG_HOME": str(root / "xdg-config"),
        "XDG_CACHE_HOME": str(root / "xdg-cache"), "TMPDIR": str(root / "tmp"),
        "CLAUDE_RUN_ROOT": str(root / "claude"), "KIMI_RUN_ROOT": str(root / "kimi"),
        "PYTHONPATH": f"{Path.cwd() / 'src'}:{Path.cwd()}", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "KIMI_DISABLE_TELEMETRY": "1",
    }  # fmt: skip
    kimi = shutil.which("kimi")
    if kimi:
        env["KIMI_BIN"] = kimi
    if endpoint is not None:  # the rehearsal: the fake endpoint, no key
        env |= {"LLM_BASE_URL": endpoint, "LLM_API_KEY": "dry"}
        return env
    key = os.environ["ANTHROPIC_API_KEY"]
    env |= {"LLM_BASE_URL": "https://api.anthropic.com/v1", "LLM_API_KEY": key}
    if adapter == "claude":
        env |= {
            "ANTHROPIC_API_KEY": key, "ANTHROPIC_MODEL": lib.MODEL,
            "ANTHROPIC_SMALL_FAST_MODEL": lib.MODEL, "ANTHROPIC_DEFAULT_HAIKU_MODEL": lib.MODEL,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": lib.MODEL, "ANTHROPIC_DEFAULT_OPUS_MODEL": lib.MODEL,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1",
            "DISABLE_AUTOUPDATER": "1", "DISABLE_ERROR_REPORTING": "1",
        }  # fmt: skip
    return env


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=float, default=4.0)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--timeout", type=int, default=1800, help="seconds per runner process")
    p.add_argument("--parts", default="A,B", help="A (the 20-case slice), B (complex), or both")
    p.add_argument("--b", choices=("full", "sample"), default="full",
                   help="full: every complex case r10 ran (stage4_cases_full.json, 321 cases); "
                        "sample: the 20 of the A/B round (stage4_cases_b.json)")  # fmt: skip
    p.add_argument("--b-part", default="1of1", help="KofM: the K-th of M interleaved shares of B")
    p.add_argument("--cases", default="", help="only these case ids (comma-separated)")
    p.add_argument("--runs", type=int, default=1, help="runs of each case (one after another)")
    a = p.parse_args()
    lib.need_key()
    k, m = (int(x) for x in re.split(r"of|/", a.b_part))
    if not 1 <= k <= m:
        sys.exit(f"--b-part {a.b_part}: K/M with 1 <= K <= M")
    b = json.loads((HERE / ("stage4_cases_full.json" if a.b == "full" else "stage4_cases_b.json")).read_text())
    b = [c for i, c in enumerate(b) if i % m == k - 1]
    print(f"part B: {a.b}, share {k}/{m}: {len(b)} cases, "
          f"{sum(len(c['r10']) for c in b)} arm-cases (r10 spent ${sum(x['usd'] for c in b for x in c['r10'].values()):.2f})",
          flush=True)  # fmt: skip
    # part A (the 20-case slice) first, then part B
    wanted = {x.strip() for x in a.parts.split(",")}
    parts = [*([json.loads((HERE / "stage4_cases.json").read_text())] if "A" in wanted else []),
             *([b] if "B" in wanted else [])]  # fmt: skip
    if a.cases:
        wanted_ids = {x for x in a.cases.split(",") if x}
        parts = [[c for c in part if c["case"] in wanted_ids] for part in parts]
    parts = [part for part in parts for _ in range(a.runs)]  # each run of the cases in turn
    chosen = [c for part in parts for c in part]
    ledger = lib.Ledger("stage4", a.cap, a.out)
    raw = a.out / "stage4-runs"
    endpoint, server = None, None
    if lib.dry():
        port = socket.socket()
        port.bind(("127.0.0.1", 0))
        number = port.getsockname()[1]
        port.close()
        server = subprocess.Popen([sys.executable, str(HERE / "fake_endpoint.py"), str(number)])
        endpoint = f"http://127.0.0.1:{number}/v1"
        time.sleep(1)
    dearest = 0.0  # the dearest case so far: a process of n cases is estimated at n times it
    try:
        for part, arm in [(p, x) for p in parts for x in a.arms.split(",") if x]:
            adapter, variant = ARMS[arm]
            if lib.dry() and adapter == "claude":
                print("dry: claude not rehearsed (its runners start the bundled CLI)", flush=True)
                continue
            for suite in SUITES:
                mine = [c for c in part if c["suite"] == suite and arm in c["r10"]]
                groups: dict[str, list[dict[str, Any]]] = {}
                for c in mine:
                    groups.setdefault(c["r10_process"], []).append(c)
                for r10_process, cases in groups.items():
                    # Claude and Kimi: a process per case, as r10's launcher ran them
                    units = [[c] for c in cases] if adapter in ("claude", "kimi") else [cases]
                    for unit in units:
                        if ledger.stopped:
                            break
                        left = a.cap - ledger.usd
                        if ledger.usd + dearest * len(unit) >= a.cap:
                            ledger.stopped = (f"cap ${a.cap:g}: spent ${ledger.usd:.6f}, next "
                                              f"process estimated ${dearest * len(unit):.6f}")  # fmt: skip
                            print(ledger.stopped, flush=True)
                            break
                        dearest = run_unit(ledger, arm, adapter, variant, suite, r10_process,
                                           unit, left, raw, endpoint, a.timeout, dearest)  # fmt: skip
    finally:
        if server is not None:
            server.terminate()
    report(ledger, chosen)
    ledger.details()


def run_unit(
    ledger: lib.Ledger, arm: str, adapter: str, variant: str, suite: str, r10_process: str,
    unit: list[dict[str, Any]], left: float, raw: Path, endpoint: str | None, timeout: int,
    dearest: float,
) -> float:  # fmt: skip
    ids = [c["case"] for c in unit]
    name = f"{arm}-{suite}-{r10_process}" + (f"-{ids[0]}" if len(unit) == 1 else "")
    out = raw / name
    out.mkdir(parents=True, exist_ok=True)
    model = ["--scripted"] if lib.dry() and suite == "complex" else ["--model", lib.MODEL]
    command = [
        sys.executable, "-m", f"benchmark.cost.{suite}", *model, "--adapter", adapter,
        "--variant", variant, *flags(suite, r10_process), "--max-usd", f"{left:.6f}",
        "--cases", ",".join(ids), "--out", str(out / "run"),
    ]  # fmt: skip
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="haiku-s4-") as tmp:
        env = env_for(adapter, Path(tmp), endpoint)
        if lib.dry() and variant == "sandbox-agent":
            env["TRELLIS_BENCH_SANDBOX_CLIENT"] = "unix-local"
        print(f"== {name}: {' '.join(command[1:])}", flush=True)  # no key in the command
        with (out / "log.txt").open("w") as log:
            try:
                code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=timeout, check=False).returncode  # fmt: skip
            except subprocess.TimeoutExpired:
                code = 124
    rows = {}
    jsonl = out / "run.jsonl"
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r.get("case")] = r
    tail = " ".join((out / "log.txt").read_text().splitlines()[-3:])[-300:]
    for c in unit:
        mark = ledger.mark()
        r = rows.get(c["case"])
        usd = float((r or {}).get("usd") or 0)
        ledger.usd += usd
        if r is not None:  # tokens as the runner's rows count them
            turns = r.get("turns") or [r]
            ledger.tokens_in += sum(int(t.get("input_tokens") or 0) for t in turns)
            ledger.tokens_out += sum(int(t.get("output_tokens") or 0) for t in turns)
            ledger.calls += int(sum(float(t.get("model_calls") or 0) for t in turns))
        dearest = max(dearest, usd)
        was = c["r10"][arm]["passed"]
        now = passed(suite, r) if r is not None else None
        ledger.record(
            mark, raw=json.dumps(r, default=str) if r is not None else (out / "log.txt").read_text(),
            case=c["case"], adapter=arm, variant=variant, suite=suite, group=c["group"],
            category=c["category"], r10_passed=was, outcome="ran" if r is not None else "missing",
            passed=now, exit=code, r10_usd=c["r10"][arm]["usd"],
            # a row r10's judging called a TEST fault (a known-bad scorer) is no regression
            test_fault=bool(c["r10"][arm].get("test_fault")),
            regression=bool(was and now is not True and not c["r10"][arm].get("test_fault")),
            reply=" | ".join(str(x) for x in ((r or {}).get("answers") or []))[:600]
            or str(((r or {}).get("turns") or [r or {}])[-1].get("answer") or "")[:600],
            # what the runner saw the model do: its calls, the question channel, the schedule made
            asked_via=(r or {}).get("channel") or (r or {}).get("via"),
            runner=json.dumps({k: (r or {}).get(k) for k in ("via", "channel", "asked", "calls", "made", "harness_side")
                               if (r or {}).get(k) not in (None, [], "")}, default=str)[:600],
            problems=[] if now or r is None else misses(r)[:5],
            failure="" if now else ("no row: " + tail if r is None else
                                    "; ".join(misses(r)[:3])[:300]),
        )  # fmt: skip
    print(f"   exit {code}, {time.monotonic() - began:.0f}s", flush=True)
    return dearest


def misses(row: dict[str, Any]) -> list[str]:
    """What a row's runner found wrong: its ``problems``, or (the complex suite, which scores
    each turn) each failed turn's score, failed checks and what the harness itself showed."""
    if row.get("problems"):
        return [str(x)[:300] for x in row["problems"]]
    found = []
    for t in row.get("turns") or []:
        score = t.get("score") or {}
        if score.get("correct") is not True:
            wrong = {k: v for k, v in score.items() if k not in ("correct", "kind") and v not in (None, [], "", {})}
            checks = [c.get("why") for c in t.get("checks") or [] if not c.get("ok")]
            found.append(f"turn {t.get('turn')}: {json.dumps(wrong, default=str)[:400]} checks {checks} "
                         f"{t.get('status')} {t.get('error_code') or ''}".strip())  # fmt: skip
    return found or ["no turn scored correct"]


def report(ledger: lib.Ledger, chosen: list[dict[str, Any]]) -> None:
    rows = []
    for arm, group in [(a, g) for g in ("A", "B") for a in ARMS]:
        mine = [r for r in ledger.records if r["adapter"] == arm
                and r["group"].startswith("complex-") == (group == "B")]  # fmt: skip
        if not mine:
            continue
        rows.append([
            group, arm, len(mine), sum(1 for r in mine if r["r10_passed"]),
            sum(1 for r in mine if r["passed"] is True),
            sum(1 for r in mine if r["regression"]),
            sum(1 for r in mine if r.get("test_fault")),
            ", ".join(r["case"] for r in mine if r["regression"])[:200] or "-",
            f"{sum(r['usd'] for r in mine):.4f}", f"{sum(r['r10_usd'] for r in mine):.4f}",
        ])  # fmt: skip
    # a question asked in prose or with the question tool, per arm (shape cases want the tool)
    asked: dict[str, dict[str, int]] = {}
    for r in ledger.records:
        if r.get("suite") == "asking" and str(r["case"]).startswith("shape-"):
            by = asked.setdefault(f"{r['adapter']} {r['case']}", {})
            how = str(r.get("asked_via") or "not asked")
            by[how] = by.get(how, 0) + 1
    asking_note = ("Shape cases, how the question was asked (the tool, or 'text': in prose): "
                   + "; ".join(f"{k}: {', '.join(f'{h} {n}' for h, n in v.items())}" for k, v in sorted(asked.items()))
                   if asked else "")  # fmt: skip
    ledger.report(
        f"Stage 4 ({os.environ.get('HAIKU_CODE', 'main')}): regression slice against r10" + (" [DRY]" if lib.dry() else ""),
        ["part", "arm", "cases run", "passed in r10", "passed now", "r10 pass -> now fail", "r10 TEST faults",
         "those cases", "usd", "r10 usd"],
        rows,
        [f"{len(chosen)} cases (stage4_cases.json): 5 skills, 5 asking, 5 schedules, 5 large-data; "
         "openai-sandbox ran no asking or schedules in r10, so it has 10. Part B: every complex "
         "case r10 ran (stage4_cases_full.json: 321 cases, 2,698 arm-cases; or the 20-case "
         "sample, stage4_cases_b.json), run in the shares --b-part names, each beside its r10 "
         "verdict; r10 TEST faults (10 arm-cases) are marked (test_fault) and not counted as "
         "regressions.",
         "One run each: a pass -> fail is where to look, not a verdict. Each runner's own output "
         "(rows, answers, log) is in stage4-runs/.",
         *([asking_note] if asking_note else [])],
    )  # fmt: skip


if __name__ == "__main__":
    main()
