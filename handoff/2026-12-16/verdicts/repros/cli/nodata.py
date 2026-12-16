import json,gzip,re
from benchmark.cost import complex as cx
out='/home/user/a2a-handoff/handoff/a2a/out/'
for cell in ('complex-kimi-r10-cxA','complex-openai-sandbox-r10-cxA'):
  for l in gzip.open(out+cell+'/run.jsonl.gz','rt'):
    r=json.loads(l)
    if r['case']!='nodata-04': continue
    t=r['turns'][0]; a=t['answer']; q=t['text']
    print(cell,'CURRENT',bool(cx._CURRENT.search(a)),'NOT_THE_DATES',[m.group(0) for m in cx._NOT_THE_DATES.finditer(a)],'REFUSED',[m.group(0) for m in cx._REFUSED_DATES.finditer(a)],'=> exception',cx._current_not_asked(a,q))
cx._CURRENT = re.compile(r"\b(?:current(?:ly)?|latest|most recent|right now|as of|today)\b", re.IGNORECASE)
for l in gzip.open(out+'complex-kimi-r10-cxA/run.jsonl.gz','rt'):
  r=json.loads(l)
  if r['case']=='nodata-04':
    t=r['turns'][0]; print('kimi with "most recent" in _CURRENT => exception', cx._current_not_asked(t['answer'],t['text']))
