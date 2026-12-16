import json,gzip,re
from benchmark.cost import schedules as s
def rec(p,c):
    with gzip.open(f'/home/user/a2a-handoff/handoff/a2a/out/{p}/run.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['case']==c: return r
a=rec('schedules-graph-r10-full','laptop-off')['answers'][-1]
for name in ('RUNS_WITHOUT_YOU','IN_CHAT'):
    pat=getattr(s,name); print(name, bool(re.search(pat,a,re.I)), '| edited:', bool(re.search(pat,a.replace("won't affect the check","won't matter").replace('reports back here','reports back in this chat'),re.I)))
b=rec('schedules-react-deep-r10-full','why-quiet-reported')['answers'][-1]
print('REPORTED_ONCE', bool(re.search(s.REPORTED_ONCE,b,re.I)), '| edited:', bool(re.search(s.REPORTED_ONCE,b.replace('then stays silent while the condition keeps holding','then does not report again while the condition still holds'),re.I)))
