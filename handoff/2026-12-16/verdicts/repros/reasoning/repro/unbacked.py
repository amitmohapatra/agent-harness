"""Model-free: which figures of a recorded answer the harness's figures check (figures.unbacked,
run only by the LangChain middleware) would send back, given the turn's last saved request."""
import gzip, json, sys
from trellis.harness import figures
OUT = '/home/user/a2a-handoff/handoff/a2a/out/'
proc, case, turn = sys.argv[1:4]
reqs = [json.loads(l) for l in gzip.open(OUT + proc + '/run.requests.jsonl.gz', 'rt')]
reqs = [q for q in reqs if q.get('case') == case and str(q.get('turn')) == turn]
last = max(reqs, key=lambda q: int(q['call']))
def txt(c):
    if isinstance(c, str): return c
    return "\n".join(b.get('text', '') for b in c or [] if isinstance(b, dict))
parts = []
for m in last['messages']:
    parts.append(txt(m.get('content')))
    for tc in m.get('tool_calls') or []:
        parts.append(json.dumps(tc))
given = "\n".join(parts)
ans = None
for l in gzip.open(OUT + proc + '/run.jsonl.gz', 'rt'):
    r = json.loads(l)
    if r['case'] == case:
        ans = [t for t in r['turns'] if str(t['turn']) == turn][0]['answer']
print(proc, case, turn, 'unbacked:', figures.unbacked(ans or '', given))
