import json,gzip
from benchmark.cost import complex as cx
q="How many Merino Crew Sweater Navy did we have in stock on 2026-06-01?"
for a in ['graph','react','openai','langgraph','deepagents','react-deep']:
    with gzip.open(f'/home/user/a2a-handoff/handoff/a2a/out/complex-{a}-r10-cxA/run.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['case']=='nodata-04':
                t=r['turns'][0]; ans=t['answer']
                print(a, t['score']['correct'], cx._current_not_asked(ans,q), bool(cx._CURRENT.search(ans)), [m.group(0) for m in cx._NOT_THE_DATES.finditer(ans)], [m.group(0) for m in cx._REFUSED_DATES.finditer(ans)])
