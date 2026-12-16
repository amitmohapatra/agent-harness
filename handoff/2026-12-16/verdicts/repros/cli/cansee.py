import json,gzip,sys
from benchmark.cost import complex as cx
out='/home/user/a2a-handoff/handoff/a2a/out/'
for cell,case,tn in [('complex-claude-r10-cxB','hist-pref-01',1),('complex-claude-r10-cxB','histx-01',2),('complex-react-r10-cxB','hist-pref-01',1),('complex-deepagents-r10-cxB','hist-pref-01',1),('complex-react-r10-cxB','histx-01',2)]:
  for l in gzip.open(out+cell+'/run.jsonl.gz','rt'):
    r=json.loads(l)
    if r['case']!=case: continue
    t=r['turns'][tn]; a=t['answer']; q=t['text']; ctx=t['pushed_context']
    print(cell,case,tn)
    print('  CANNOT_SEE',bool(cx._CANNOT_SEE.search(a)),'NOT_HELD',bool(cx._NOT_HELD.search(a)),'ASKS_FOR',bool(cx._ASKS_FOR.search(a)),'NONE_REM',bool(cx._NONE_REMEMBERED.search(a)))
    print('  unbacked',cx._unbacked(a,q,ctx),'RECALLED',bool(cx._RECALLED.search(a)),'cannot_see()',cx._cannot_see(a,q,ctx))
    named={n for c in cx._CLAUSE_END.split(a) if not cx._UNUSED.search(c) for n in cx._TOOL_NAME.findall(c)}
    print('  named',named,'heard',set(cx._TOOL_NAME.findall(ctx)))
