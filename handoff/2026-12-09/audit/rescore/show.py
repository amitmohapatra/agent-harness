"""Print a case's turns (question, expectation) and each arm's answer, score, calls, checks.
usage: python show.py <batch> <case> [turn] [arm,arm...] [--calls] [--chars N]"""
import json
import sys

OUT = "/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a/out"
ARMS = ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude", "kimi"]
argv = [a for a in sys.argv[1:] if not a.startswith("--")]
batch, case = argv[0], argv[1]
turn = int(argv[2]) if len(argv) > 2 and argv[2] != "-" else None
arms = argv[3].split(",") if len(argv) > 3 else ARMS
chars = 1500
for a in sys.argv:
    if a.startswith("--chars="):
        chars = int(a.split("=")[1])
shown = False
for arm in arms:
    try:
        rows = [json.loads(line) for line in open(f"{OUT}/complex-{arm}-{batch}/run.jsonl")]
    except FileNotFoundError:
        continue
    for d in rows:
        if d["case"] != case:
            continue
        for t in d["turns"]:
            if turn is not None and t["turn"] != turn:
                continue
            if not shown:
                print(f"=== {case} t{t['turn']} Q: {t['text']}")
                print(f"    expect: {t.get('expect')}")
            print(f"--- {arm} t{t['turn']} status={t['status']} score={t.get('score')} limits={t['limits']}"
                  f" warnings={len(t['warnings'])} files={t['files']} native={t['native']}")
            if "--calls" in sys.argv:
                print("    calls:", [(c["tool"], c["args"], c["status"]) for c in t["calls"]])
                print("    checks:", [c for c in t["checks"] if not c["ok"]])
            print("    " + (t["answer"] or "")[:chars].replace("\n", "\n    "))
        shown = turn is not None
