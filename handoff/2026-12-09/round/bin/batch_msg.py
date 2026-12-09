"""Short per-arm lines for one batch NAME (e.g. cxA): rows/expected, correct, error kinds, cost,
median latency, $/turn; plus ledger total, wave loads. usage: batch_msg.py <suite> <NAME>"""
import json, os, statistics, sys, subprocess
A = "/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a"
suite, name = sys.argv[1], sys.argv[2]
acc = {}
for l in open(f"{A}/accept.jsonl"):
    x = json.loads(l)
    if x["process"].startswith(suite + "-") and x["process"].endswith("-" + name):
        acc[x["process"]] = x
led = json.loads(subprocess.run([f"/home/user/wt-skills/.venv/bin/python", f"{A}/bin/ledger.py", "--json"],
                                capture_output=True, text=True).stdout)
cost = {r["process"]: r["harness_usd"] for r in led["rows"]}
for arm in ("react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude", "kimi"):
    p = f"{suite}-{arm}-{name}"
    rows = [json.loads(l) for l in open(f"{A}/out/{p}/run.jsonl")] if os.path.exists(f"{A}/out/{p}/run.jsonl") else []
    if suite == "complex":
        turns = [t for r in rows if not r.get("not_applicable") for t in r["turns"]]
        scored = [t["score"]["correct"] for t in turns if t.get("score") and t["score"]["correct"] is not None]
        lat = [t["seconds"] for t in turns]
        nt = len(turns)
        right = f"{sum(scored)}/{len(scored)}"
        judge = sum(1 for t in turns if t.get("score") and t["score"]["correct"] is None)
    else:
        nt = sum(max(len(r.get("answers") or []), 1) for r in rows)
        right = f"{sum(r['passed'] for r in rows)}/{len(rows)} cases"
        lat = [r["seconds"] for r in rows]
        judge = 0
    a = acc.get(p, {})
    c = cost.get(p, 0)
    print(f"{arm:<10} rows {a.get('rows')}/{a.get('expected')} {a.get('verdict')} correct {right} unscored {judge} "
          f"errors {a.get('errors') or 'none'} ${c:.4f} ${c / max(nt, 1):.5f}/turn median {statistics.median(lat) if lat else '-'}s"
          + (f" models {a.get('models')}" if a.get("models") else ""))
print(f"ledger ${led['total']:.4f}, headroom ${48 - led['total']:.2f}")
for l in open(f"{A}/waves.txt"):
    if f"{suite} {name} wave" in l:
        print(l.strip())
