import json,gzip,re
from benchmark.cost import complex as cx
for l in gzip.open('/home/user/a2a-handoff/handoff/a2a/out/complex-claude-r10-cxB/run.jsonl.gz','rt'):
  r=json.loads(l)
  if r['case']=='hist-pref-01':
    t=r['turns'][1]
    a=re.sub(r'\([^)]*\d[^)]*\)','',t['answer'])  # drop the bracketed format examples
    print('without examples: cannot_see =',cx._cannot_see(a,t['text'],t['pushed_context']),'unbacked',cx._unbacked(a,t['text'],t['pushed_context']))
