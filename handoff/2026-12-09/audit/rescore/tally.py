"""Per-arm totals and flips between the recorded scores and a rescoring folder.
usage: python tally.py <outdir> [--common]   (--common: the like-for-like set: no carry cases, no judge-only)"""
import collections
import glob
import json
import sys

d = sys.argv[1]
common = "--common" in sys.argv
ARMS = ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude", "kimi"]
rows = [json.loads(line) for f in sorted(glob.glob(f"{d}/*.jsonl")) for line in open(f)]
if common:
    rows = [r for r in rows if not r["case"].startswith("carry-")]
tot = collections.defaultdict(lambda: collections.Counter())
flips = []
for r in rows:
    key = (r["arm"], r["run"][-3:])
    rec, new = r["recorded"].get("correct"), r["rescored"].get("correct")
    c = tot[key]
    c["turns"] += 1
    c["rec_n"] += rec is not None
    c["rec_ok"] += rec is True
    c["new_n"] += new is not None
    c["new_ok"] += new is True
    c["judge"] += r["kind"] == "judge"
    c["unverified"] += bool(r["rescored"].get("unverified"))
    c["excluded"] += bool(r["rescored"].get("needs_memory"))
    if rec != new:
        flips.append((r["case"], r["turn"], r["arm"], r["run"][-3:], rec, new, r["rescored"].get("audit_rule") or "",
                      {k: r["rescored"].get(k) for k in ("missing", "made_up", "forbidden") if r["rescored"].get(k)}))
print(f"{'arm':11} {'batch':5} {'turns':>5} {'recorded':>12} {'rescored':>12} judge unver excl")
for b in ("cxA", "cxB"):
    for a in ARMS:
        c = tot[(a, b)]
        if not c:
            continue
        print(f"{a:11} {b:5} {c['turns']:5} {c['rec_ok']:4}/{c['rec_n']:<3} {c['rec_ok'] / c['rec_n']:.3f}"
              f" {c['new_ok']:4}/{c['new_n']:<3} {c['new_ok'] / max(c['new_n'], 1):.3f} {c['judge']:5} {c['unverified']:5} {c['excluded']:4}")
for a in ARMS:
    ca, cb = tot[(a, "cxA")], tot[(a, "cxB")]
    rn, ro, nn, no = ca["rec_n"] + cb["rec_n"], ca["rec_ok"] + cb["rec_ok"], ca["new_n"] + cb["new_n"], ca["new_ok"] + cb["new_ok"]
    print(f"{a:11} A+B   rec {ro}/{rn} {ro / rn:.3f}  new {no}/{nn} {no / max(nn, 1):.3f}")
print(f"\nflips: {len(flips)}")
for f in sorted(flips):
    print("  ", *f)
