"""Build the round's report from $A/out/.

usage: report.py [--include-smoke] [--out DIR]
Writes (DIR, default $A/report):
  questions.csv, questions.jsonl  one row per question turn per adapter
  summary.md                      per adapter x category: questions, share correct, cost per turn,
                                  median and p90 latency, total cost
  by-category/<suite>--<category>.md  each question once, every adapter's output, cost, latency

What each suite records (the runners, unchanged):
  complex   per turn: text, answer, score.correct, seconds, tokens; dollars per CASE only. A turn's
            cost here is its tokens priced on Haiku 5.5's card (per-call mean prompt picks the
            card, as complex.Spend does), scaled so the case's turns sum to the case's "usd".
            cost_scope = "turn" (exact when the case has one turn), "turn-est" otherwise.
  skills, schedules, asking
            per CASE: answers (skills cut to 600 chars, asking 500), passed, seconds, usd, tokens;
            no question text: it is joined from the suite's cases() (the code at the commit run).
            A case's cost, seconds and tokens are split evenly over its turns: cost_scope
            "case/N". pass is the case's.
  freeconv  per turn: message, answer, verdict (None: not scored), usd, seconds, tokens.
No key, no network.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import statistics
import sys
from collections import defaultdict

A = os.environ["A2A_HOME"]
_CO = os.environ.get("CHECKOUT") or os.environ["CHECKOUT"]
sys.path[:0] = [_CO + "/src", _CO]
from benchmark.cost import prices  # noqa: E402

HAIKU = prices.PRICES["claude-haiku-5-5"]
FIELDS = ["suite", "category", "case", "turn", "adapter", "input", "output", "passed", "cost_usd",
          "cost_scope", "latency_s", "input_tokens", "output_tokens", "cached_tokens", "model_calls",
          "status", "error", "process"]


def _lines(path):
    opener = open
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path, opener = path + ".gz", gzip.open  # wave.sh gzips run.jsonl once accepted
    if not os.path.exists(path):
        return []
    out = []
    for line in opener(path, "rt"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _arm(process):
    """complex-react-deep-pilot -> (suite, arm)."""
    suite, rest = process.split("-", 1)
    for arm in ("openai-sandbox", "react-deep", "react", "langgraph", "graph", "deepagents", "openai", "claude", "kimi"):
        if rest == arm or rest.startswith(arm + "-"):
            return suite, arm
    return suite, rest


def turn_price(t):
    calls = max(int(t.get("model_calls") or 0), 1)
    inp = int(t.get("input_tokens") or 0)
    card = HAIKU.card(inp / calls)
    return prices.dollars(card, input_tokens=inp, output_tokens=int(t.get("output_tokens") or 0),
                          cached=int(t.get("cached_tokens") or 0),
                          written=int(t.get("cache_written_tokens") or 0),
                          written_1h=int(t.get("cache_written_1h_tokens") or 0))


def complex_rows(folder, process, arm):
    out = []
    for case in _lines(os.path.join(folder, "run.jsonl")):
        if case.get("not_applicable"):
            continue
        turns = case.get("turns") or []
        est = [turn_price(t) for t in turns]
        total = sum(est)
        usd = float(case.get("usd") or 0)
        for t, e in zip(turns, est):
            score = t.get("score") or {}
            cost = usd * e / total if total > 0 else (usd / len(turns) if turns else 0)
            out.append({
                "suite": "complex", "category": case.get("category"), "case": case.get("case"),
                "turn": t.get("turn"), "adapter": arm, "input": t.get("text"), "output": t.get("answer"),
                "passed": score.get("correct") if score else None, "cost_usd": round(cost, 6),
                "cost_scope": "turn" if len(turns) == 1 else "turn-est",
                "latency_s": t.get("seconds"), "input_tokens": t.get("input_tokens"),
                "output_tokens": t.get("output_tokens"), "cached_tokens": t.get("cached_tokens"),
                "model_calls": t.get("model_calls"), "status": t.get("status"),
                "error": (t.get("error") or "")[:300] or None, "process": process,
            })
    return out


_CASES = {}


def checkout_of(suite):
    """The checkout a suite ran from: $A/checkouts.json {suite: path}, else /home/user/wt-skills."""
    try:
        return json.load(open(os.path.join(A, "checkouts.json"))).get(suite) or os.environ["CHECKOUT"]
    except (OSError, json.JSONDecodeError):
        return os.environ["CHECKOUT"]


def suite_texts(suite):
    """id -> the user's messages, from the suite's own checkout (a subprocess: two checkouts'
    benchmark packages cannot share one interpreter)."""
    if suite not in _CASES:
        import subprocess
        co = checkout_of(suite)
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{co}/src:{co}", "PYTHONDONTWRITEBYTECODE": "1",
               "HOME": "/var/tmp/a2a-tmp"}
        r = subprocess.run([sys.executable, os.path.join(A, "bin", "casedump.py"), suite],
                           cwd=co, env=env, capture_output=True, text=True, timeout=300)
        _CASES[suite] = json.loads(r.stdout) if r.returncode == 0 else {}
        if r.returncode:
            print(f"warning: {suite} cases not read from {co}: {r.stderr[-300:]}", file=sys.stderr)
    return _CASES[suite]


def case_rows(folder, process, suite, arm):
    out = []
    defs = suite_texts(suite)
    for row in _lines(os.path.join(folder, "run.jsonl")):
        texts = list(defs.get(row.get("case")) or [])
        answers = list(row.get("answers") or [])
        if row.get("fired"):  # a schedule fired by the suite: its runs' outputs, after the chat's
            answers += [f"[fired] {f}" for f in row["fired"]]
            texts = texts + ["[the schedule fires]"] * len(row["fired"])
        n = max(len(texts), len(answers), 1)
        for i in range(n):
            out.append({
                "suite": suite, "category": row.get("category"), "case": row.get("case"),
                "turn": i if "repeat" not in row else f"{row['repeat']}.{i}", "adapter": arm,
                "input": texts[i] if i < len(texts) else None,
                "output": answers[i] if i < len(answers) else None,
                "passed": row.get("passed"), "cost_usd": round(float(row.get("usd") or 0) / n, 6),
                "cost_scope": f"case/{n}", "latency_s": round(float(row.get("seconds") or 0) / n, 3),
                "input_tokens": round((row.get("input_tokens") or 0) / n),
                "output_tokens": round((row.get("output_tokens") or 0) / n),
                "cached_tokens": round((row.get("cached_tokens") or 0) / n),
                "model_calls": round((row.get("model_calls") or 0) / n, 2),
                "status": ",".join(str(s) for s in row.get("statuses", []) or []) or row.get("status"),
                "error": "; ".join(row.get("problems") or [])[:300] or None, "process": process,
            })
    return out


def freeconv_rows(folder, process):
    rows = _lines(os.path.join(folder, "run.jsonl"))
    if not rows:
        for f in sorted(glob.glob(os.path.join(folder, "run.cells", "*.jsonl"))):
            rows += _lines(f)
    seen, out = set(), []
    for r in rows:
        if "turn" not in r or "cell" not in r:
            continue
        key = (r.get("cell"), r.get("conversation"), r.get("turn"), r.get("need"))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "suite": "freeconv", "category": f"{r.get('conversation')}:{r.get('need')}",
            "case": r.get("conversation"), "turn": r.get("turn"), "adapter": r.get("adapter"),
            "input": r.get("message"), "output": r.get("answer"), "passed": r.get("verdict"),
            "cost_usd": r.get("usd"), "cost_scope": "turn", "latency_s": r.get("seconds"),
            "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
            "cached_tokens": r.get("cached_tokens"), "model_calls": r.get("model_calls"),
            "status": r.get("status"), "error": (r.get("error") or "")[:300] or None, "process": process,
        })
    return out


def collect(include_smoke, include_pilot=False):
    rows = []
    for folder in sorted(glob.glob(os.path.join(A, "out", "*"))):
        process = os.path.basename(folder)
        if not os.path.isdir(folder) or (process.endswith("-smoke") and not include_smoke) \
                or (process.endswith("-pilot") and not include_pilot):
            continue
        suite, arm = _arm(process)
        if suite == "complex":
            rows += complex_rows(folder, process, arm)
        elif suite in ("skills", "schedules", "asking"):
            rows += case_rows(folder, process, suite, arm)
        elif suite == "freeconv":
            rows += freeconv_rows(folder, process)
    return rows


def pct(values, q):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["suite"], r["adapter"], r["category"])].append(r)
        groups[(r["suite"], r["adapter"], "ALL")].append(r)
    lines = ["| suite | adapter | category | questions | scored | share correct | cost/turn $ | "
             "median s | p90 s | total $ |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (suite, adapter, cat), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] == "ALL", kv[0][2])):
        scored = [r for r in g if r["passed"] is not None]
        right = sum(1 for r in scored if r["passed"] is True)
        share = f"{right}/{len(scored)} ({right / len(scored):.0%})" if scored else "-"
        cost = sum(float(r["cost_usd"] or 0) for r in g)
        lat = [float(r["latency_s"]) for r in g if r["latency_s"] is not None]
        med = pct(lat, 0.5)
        p90 = pct(lat, 0.9)
        lines.append(f"| {suite} | {adapter} | {'**all**' if cat == 'ALL' else cat} | {len(g)} | {len(scored)} | {share} | "
                     f"{cost / len(g):.5f} | {med if med is None else round(med, 1)} | "
                     f"{p90 if p90 is None else round(p90, 1)} | {cost:.4f} |")
    return lines


def _cell(text, n=400):
    t = (text or "").replace("|", "\\|").replace("\n", " ")
    return t if len(t) <= n else t[:n] + "..."


def by_category(rows, folder):
    os.makedirs(folder, exist_ok=True)
    cats = defaultdict(list)
    for r in rows:
        cats[(r["suite"], r["category"])].append(r)
    for (suite, cat), g in cats.items():
        qs = defaultdict(dict)
        for r in g:
            qs[(r["case"], str(r["turn"]))][r["adapter"]] = r
        out = [f"# {suite} / {cat}", "", f"{len(qs)} questions, adapters: "
               + ", ".join(sorted({r['adapter'] for r in g})), ""]
        for (case, turn), by in sorted(qs.items()):
            first = next(iter(by.values()))
            out += [f"## {case} turn {turn}", "", f"**Input:** {_cell(first['input'], 2000)}", "",
                    "| adapter | passed | cost $ | latency s | output |", "|---|---|---|---|---|"]
            for adapter, r in sorted(by.items()):
                out.append(f"| {adapter} | {r['passed']} | {float(r['cost_usd'] or 0):.5f} ({r['cost_scope']}) | "
                           f"{r['latency_s']} | {_cell(r['output'])} |")
            out.append("")
        safe = f"{suite}--{cat}".replace("/", "_").replace(":", "_")
        with open(os.path.join(folder, safe + ".md"), "w") as fh:
            fh.write("\n".join(out) + "\n")
    return len(cats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--include-smoke", action="store_true")
    p.add_argument("--include-pilot", action="store_true")
    p.add_argument("--out", default=os.path.join(A, "report"))
    args = p.parse_args()
    rows = collect(args.include_smoke, args.include_pilot)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "questions.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    with open(os.path.join(args.out, "questions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    summary = summarize(rows)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("# Summary per adapter and category\n\nCost per turn: complex turns priced from their "
                 "tokens and scaled to the case's recorded dollars; skills/schedules/asking split per case "
                 "(see questions.csv cost_scope). Latency: complex/freeconv per turn; the others a case's "
                 "seconds over its turns.\n\n" + "\n".join(summary) + "\n")
    n = by_category(rows, os.path.join(args.out, "by-category"))
    print(f"{len(rows)} question rows, {n} category files -> {args.out}")


if __name__ == "__main__":
    main()
