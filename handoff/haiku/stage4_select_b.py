# How stage4_cases_b.json was chosen (run once, by hand): part B of stage 4, the 20 complex cases
# of the earlier A/B round (q_claude.sh), with each arm's r10 result from rep-final, and the rows
# r10's judging called TEST faults (r10-all-failures-cli.md, r10-all-failures-frameworks.md): a
# known-bad scorer is marked so it is not counted as a regression.
# usage: python3 stage4_select_b.py <out.json>
import collections
import json
import re
import sys

V = "/home/user/a2a-scratch/verdicts"
IDS = ("whatif-03 long-multi-02 advdata-05 edge-05 bf3-analytics-01 aggregate-04 layers-large "
       "long-data-04 edge-06 long-data-03 stats-01 stats-02 aggregate-08 aggregate-03 formula-06 "
       "formula-02 long-multi-01 multihop-07 edge-07 long-data-08").split()
MAIN = ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "openai-sandbox",
        "claude", "kimi"]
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
                if c in IDS:
                    faults.add((arm, c))
rows = [json.loads(l) for l in open(f"{V}/rep-final/questions.jsonl")]
per = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if "-r10-" not in r["process"] or r["suite"] != "complex" or r["case"] not in IDS:
        continue
    head = r["process"].split("-r10-")[0]
    arm = head[len("complex") + 1:]
    if arm in MAIN:
        per[(r["case"], r["category"], r["process"].split("-r10-")[1])][arm].append(r)
out = []
for (case, cat, proc), arms in sorted(per.items()):
    out.append({"group": "complex-b", "suite": "complex", "category": cat, "case": case,
                "r10_process": proc,
                "r10": {a: {"passed": all(x["passed"] for x in v), "turns": len(v),
                            "usd": round(sum(x["cost_usd"] or 0 for x in v), 6),
                            "test_fault": (a, case) in faults} for a, v in arms.items()}})
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out), "cases;", sum(len(c["r10"]) for c in out), "arm-cases;",
      sum(x["passed"] for c in out for x in c["r10"].values()), "passed in r10;",
      sorted(faults), "TEST faults among them;",
      round(sum(x["usd"] for c in out for x in c["r10"].values()), 3), "USD in r10")
