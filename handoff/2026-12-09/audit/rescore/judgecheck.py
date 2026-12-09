"""Can benchmark/cost/judge.py build packets from these runs, arms hidden? (in memory; writes nothing
but a decompressed copy of each run under audit/judgecheck/). Counts judge-only turns per arm and batch.
usage: PYTHONPATH=<checkout>/src:<checkout> python judgecheck.py"""
import gzip
import json
import os
import shutil

from benchmark.cost import judge

OUT = "/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a/out"
TMP = "/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/audit/judgecheck"
ARMS = ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude", "kimi"]
os.makedirs(TMP, exist_ok=True)
for b in ("cxA", "cxB"):
    for arm in ARMS:
        name = f"complex-{arm}-{b}"
        src = f"{OUT}/{name}"
        stem = f"{TMP}/{name}"
        shutil.copyfile(f"{src}/run.jsonl", stem + ".jsonl")
        with gzip.open(f"{src}/run.requests.jsonl.gz", "rt") as fi, open(stem + ".requests.jsonl", "w") as fo:
            shutil.copyfileobj(fi, fo)
        # as documented: --run is the run's --out (stem); naive use on the folder finds nothing
        naive, _ = judge.packets(src + "/run", arm=arm)  # run.jsonl + run.requests.jsonl (not .gz)
        pk, key = judge.packets(stem, arm=arm)
        judge_only = [p for p in pk if p["kind"] == "judge"]
        empty_input = sum(1 for p in pk if not p["model_input"])
        text = json.dumps(pk)
        leaks = {w: text.count(w) for w in (f'"{arm}"', f"complex-{arm}", "adapter", "\"arm\"") if w in text}
        print(f"{name:26} packets {len(pk):3} (from the folder as stored: {len(naive)} with "
              f"{sum(1 for p in naive if p['model_input'])} holding requests) judge-only {len(judge_only)} "
              f"no-model_input {empty_input} key-has-arm {all(k['arm'] == arm for k in key)} name-in-packets {leaks}")
        names = {m.get("name") for p in pk for q in p["model_input"] for m in q["messages"]
                 if m.get("role") == "assistant" and m.get("name")}
        tools = sorted({(t.get("function") or t).get("name", "?") for p in pk for q in p["model_input"]
                        for t in (q.get("tools") or []) if isinstance(t, dict)})
        print(f"    assistant message names {sorted(names)}; tools offered {len(tools)}: "
              f"{[t for t in tools if t not in ('find_sku','sku_details','price_history','stock_level','supplier_info','supplier_portal','store_list','sales_summary','sales_rows','sku_catalog','store_audit','margin_feed','demand_forecast','warehouse_scan')][:12]}")
        for p in judge_only:
            k = next(k for k in key if k["packet"] == p["packet"])
            print(f"    judge-only: {k['case']} t{k['turn']} model_input requests {len(p['model_input'])}")
