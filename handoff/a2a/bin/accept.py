"""Accept a process's output on its rows, not its exit code.

usage: accept.py <process name> <suite> <arm> <cases value>   (cases "" or "-": the suite's default)
Prints one line ACCEPT/REJECT with counts; exit 0 accept, 4 provider failures only (rerun pass),
5 any other problem (stop the batch).

Checks:
  rows      cases written == cases asked for (complex: the arm's applicable ones, complex.applies,
            not scripted-only, a coding case only where the variant codes)
  errors    turns by kind: provider (complex.provider_failed), limit (step/output limit reached:
            the agent's outcome, reported, not an error of the run), cap (STOPPED), other
            (ERROR/TIMEOUT/CANCELLED/RAISED not provider, or a skills/schedules turn whose status
            or answer is an error)
  models    claude: every reply in the CLI's session files names claude-haiku-5-5;
            kimi: the models the watcher saw in Kimi's live usage logs (run/<p>/kimi-models.txt)
  cache     the arm's first model call: cache read tokens (cross-run cache sharing)
  blockers  blockers.py on this process: REJECT when a tool result shows a refused or missing path
            the harness told the model (class 1told) or a delivered file is empty (class 5); every
            other hit (1other, 2, 3) is printed for the coordinator to read, not a reason to stop
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import re
import sys

A = os.environ["A2A_HOME"]
_CO = os.environ.get("CHECKOUT") or os.environ["CHECKOUT"]
sys.path[:0] = [_CO + "/src", _CO]
MODEL = "claude-haiku-5-5"
ERRORISH = {"ERROR", "TIMEOUT", "CANCELLED", "RAISED"}
PROVIDER_WORDS = re.compile(r"\b(429|500|502|503|504|529)\b|overloaded|rate.?limit|timed? ?out|APIConnection|Connection(Error| reset| refused)", re.I)
ARMS = {"react": ("react", "main"), "react-deep": ("react", "deep"), "openai-sandbox": ("openai", "sandbox-agent")}


def lines(path):
    """A JSON-lines file's objects; <path>.gz read when only that is there (wave.sh gzips a
    process's run.jsonl once it is accepted)."""
    opener = open
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path, opener = path + ".gz", gzip.open
    if not os.path.exists(path):
        return []
    out = []
    for line in opener(path, "rt"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def expected(suite, adapter, variant, cases):
    if suite == "complex":
        from benchmark.cost import complex as cx, variants
        coding = variants.codes(adapter, variant)
        chosen = cx.picked(cases, cx.cases())
        return [c.id for c in chosen if cx.applies(c, adapter, variant) and not c.scripted
                and not (c.coding and not coding)]
    mod = __import__(f"benchmark.cost.{suite}", fromlist=["cases"])
    if suite == "asking":  # run_asking.sh runs --memory off: the runner leaves its memory cases out
        return [c.id for c in mod.chosen(mod.cases(), cases, "off")[0]]
    wanted = {c for c in cases.split(",") if c}
    return [c.id for c in mod.cases() if not wanted or c.id in wanted or c.category in wanted]


def claude_models(run):
    seen = {}
    for f in glob.glob(os.path.join(run, "xdg-data", "trellis", "claude", "**", "*.jsonl"), recursive=True):
        for x in lines(f):
            if x.get("type") == "assistant" and (x.get("message") or {}).get("usage"):
                m = str(x["message"].get("model"))
                mid = x["message"].get("id")
                seen.setdefault(m, set()).add(mid)
    return {m: len(v) for m, v in seen.items()}


def kimi_models(run):
    """Kimi: turn.ended's replyModel per turn (the model and provider Kimi says it answered
    with); usage.record only names its alias (__kimi_env_model__) per request."""
    import ast
    path = os.path.join(run, "kimi-reply-models.txt")
    if not os.path.exists(path):
        return None
    out = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            d = ast.literal_eval(line)
            name = f"{d.get('model')}" + ("" if d.get("provider") == "anthropic" else f" (provider {d.get('provider')})")
        except Exception:
            name = line
        out[name] = out.get(name, 0) + 1
    req = os.path.join(run, "kimi-models.txt")
    if os.path.exists(req):
        out["(usage.record requests)"] = sum(1 for _ in open(req))
    return out


def first_cache(folder):
    path = os.path.join(folder, "run.requests.jsonl")
    opener = open
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path, opener = path + ".gz", gzip.open
    if os.path.exists(path):
        with opener(path, "rt") as fh:
            line = fh.readline()
        if line.strip():
            x = json.loads(line)
            return {"first_call_cached": x.get("cached_tokens"), "first_call_input": x.get("input_tokens")}
    rows = lines(os.path.join(folder, "run.jsonl"))
    if rows and rows[0].get("turns"):
        t = rows[0]["turns"][0]
        return {"first_turn_cached": t.get("cached_tokens"), "first_turn_input": t.get("input_tokens"),
                "first_turn_calls": t.get("model_calls")}
    return {}


def main():
    name, suite, arm, cases = sys.argv[1:5]
    cases = "" if cases == "-" else cases
    if suite == "schedules" and not cases:
        cases = open(os.path.join(A, "bin", "schedules_off_cases.txt")).read().strip()
    adapter, variant = ARMS.get(arm, (arm, "main"))
    folder, run = os.path.join(A, "out", name), os.path.join(A, "run", name)
    want = expected(suite, adapter, variant, cases)
    rows = lines(os.path.join(folder, "run.jsonl"))
    if suite == "complex":
        rows = [r for r in rows if not r.get("not_applicable")]
    got = {r.get("case") for r in rows}
    missing = [c for c in want if c not in got]
    kinds = {"provider": [], "limit": [], "cap": [], "other": []}
    if suite == "complex":
        from benchmark.cost import complex as cx
        for r in rows:
            for t in r.get("turns", []):
                st = t.get("status")
                if st == "SUCCESS":
                    continue
                tag = f"{r['case']}#{t.get('turn')}"
                if cx.provider_failed(t):
                    kinds["provider"].append(tag)
                elif st == "STOPPED":
                    kinds["cap"].append(tag)
                elif t.get("limits"):
                    kinds["limit"].append(tag)
                elif st in ERRORISH:
                    kinds["other"].append(f"{tag} {st}: {(t.get('error') or '')[:160]}")
    else:
        for r in rows:
            statuses = r.get("statuses") or []
            bad = [s for s in statuses if s in ERRORISH]
            text = " ".join(str(a) for a in r.get("answers") or [])
            errish = bad or re.search(r"^(ERROR|TIMEOUT|RunStatus\.(ERROR|TIMEOUT))\b|code=|Traceback", text)
            if errish:
                (kinds["provider"] if PROVIDER_WORDS.search(text) else kinds["other"]).append(
                    f"{r['case']} {bad or ''}: {text[:160]}")
    report = json.load(open(os.path.join(folder, "run.json"))) if os.path.exists(os.path.join(folder, "run.json")) else None
    if report is None:
        kinds["other"].append("no run.json: the runner did not return")
    elif report.get("stopped"):
        kinds["cap"].append(f"run stopped: {report['stopped']}")
    models = None
    if arm == "claude":
        models = claude_models(run)
    elif arm == "kimi":
        models = kimi_models(run)
    model_bad = models is not None and any(m != MODEL for m in models if not m.startswith("(usage"))
    cache = first_cache(folder)
    ok_rows = not missing
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import blockers
    told, empty, hits = blockers.gate(name)
    for h in hits:
        print(f"blocker [{h['class']}] {h['case']}#{h['turn']} passed={h['passed']} ({h['source']}): {h['text']}")
    blocked = bool(told or empty)
    verdict = "ACCEPT"
    code = 0
    if kinds["other"] or model_bad or kinds["cap"] or blocked or (missing and not kinds["provider"]):
        verdict, code = "REJECT", 5
    elif kinds["provider"] or missing:
        verdict, code = "PROVIDER-RERUN", 4
    out = {"process": name, "verdict": verdict, "rows": len(rows), "expected": len(want),
           "missing": missing[:20], "errors": {k: v[:12] for k, v in kinds.items() if v},
           "models": models, "cache": cache,
           "blockers": {"1told": told, "5": empty, "other": len(hits) - told - empty,
                        "gap": blockers.Scan.gap_of(name)}}
    print(json.dumps(out))
    with open(os.path.join(A, "accept.jsonl"), "a") as fh:
        fh.write(json.dumps(out) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
