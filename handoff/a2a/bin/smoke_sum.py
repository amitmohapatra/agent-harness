"""One line per scripted smoke run: cases, not applicable, turns, failed turns (complex.turn_failed),
statuses, the failed turns (first 8). usage: smoke_sum.py <rows.jsonl>..."""
import collections, json, sys
from benchmark.cost import complex as cx
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    na = sum(1 for r in rows if r.get("not_applicable"))
    turns = [(r["case"], t) for r in rows for t in r.get("turns", [])]
    bad = [f"{c}#{t['turn']}:{t['status']}" + ("" if t["status"] != "SUCCESS" else ":" + ",".join(
        [k["check"] for k in t.get("checks", []) if not k["ok"]] + (["score"] if (t.get("score") or {}).get("correct") is False else [])))
        for c, t in turns if cx.turn_failed(t)]
    st = collections.Counter(t["status"] for _, t in turns)
    name = path.rsplit("/", 1)[-1].removesuffix(".jsonl")
    calls = sum(int(t.get("model_calls") or 0) for _, t in turns)
    print(f"{name:28} cases {len(rows):3} n/a {na:3} turns {len(turns):3} calls {calls:4} failed {len(bad):3} {dict(st)} {' '.join(bad[:8])}")
