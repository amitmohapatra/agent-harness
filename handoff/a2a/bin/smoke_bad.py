"""Each failed turn of a scripted run, one line: case, turn, status, failed checks, error head."""
import json, re, sys
from benchmark.cost import complex as cx
for l in open(sys.argv[1]):
    if not l.strip():
        continue
    r = json.loads(l)
    for t in r.get("turns", []):
        if cx.turn_failed(t):
            bad = [c["check"] for c in t.get("checks", []) if not c["ok"]]
            if (t.get("score") or {}).get("correct") is False:
                bad.append("score")
            err = re.sub(r"(sk-ant-|mk_)[A-Za-z0-9_-]+", "<REDACTED>", (t.get("error") or "")[:400])
            print(f"{r['case']}#{t['turn']} {t['status']} {bad} {err}")
