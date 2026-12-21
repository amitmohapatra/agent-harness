# How stage4_cases_full.json was chosen (run once, by hand): stage 4's part B in full, every
# complex case r10 ran on each main arm (not a sample), with each arm's r10 result from
# rep-final, and the rows r10's judging called TEST faults (r10-all-failures-cli.md,
# r10-all-failures-frameworks.md) marked, so a known-bad scorer is not counted as a regression.
# usage: python3 stage4_select_full.py <out.json>
import collections
import json
import re
import sys

V = "/home/user/a2a-scratch/verdicts"
MAIN = ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "openai-sandbox",
        "claude", "kimi"]
rows = [json.loads(l) for l in open(f"{V}/rep-final/questions.jsonl")]
complex_ids = {r["case"] for r in rows if r["suite"] == "complex" and "-r10-" in r["process"]}
faults = set()
for name in ("r10-all-failures-cli.md", "r10-all-failures-frameworks.md"):
    arm = None
    for line in open(f"{V}/{name}"):
        head = re.match(r"^#{2,4} ([a-z-]+)\b", line)
        if head and head.group(1) in MAIN:
            arm = head.group(1)
        cells = [c.strip() for c in line.split("|")]
        if arm and any(c.startswith("TEST") for c in cells):
            for c in cells:
                if c in complex_ids:
                    faults.add((arm, c))
per = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if "-r10-" not in r["process"] or r["suite"] != "complex":
        continue
    head = r["process"].split("-r10-")[0]
    arm = head[len("complex") + 1:]
    if arm in MAIN:
        per[(r["case"], r["category"], r["process"].split("-r10-")[1])][arm].append(r)
out = []
for (case, cat, proc), arms in sorted(per.items()):
    out.append({"group": "complex-full", "suite": "complex", "category": cat, "case": case,
                "r10_process": proc,
                "r10": {a: {"passed": all(x["passed"] for x in v), "turns": len(v),
                            "usd": round(sum(x["cost_usd"] or 0 for x in v), 6),
                            "test_fault": (a, case) in faults} for a, v in arms.items()}})
json.dump(out, open(sys.argv[1], "w"), indent=0)
print(len(out), "case-processes;", len({c["case"] for c in out}), "cases;",
      sum(len(c["r10"]) for c in out), "arm-cases;",
      sum(x["passed"] for c in out for x in c["r10"].values()), "passed in r10;",
      len(faults), "TEST faults;",
      round(sum(x["usd"] for c in out for x in c["r10"].values()), 3), "USD in r10")
