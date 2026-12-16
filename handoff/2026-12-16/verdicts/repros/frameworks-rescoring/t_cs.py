import json,gzip,sys
from benchmark.cost import complex as cx
def get(p,case,turn):
    with gzip.open(f'/home/user/a2a-handoff/handoff/a2a/out/{p}/run.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['case']==case: return [t for t in r['turns'] if t['turn']==turn][0]
for p,case,turn in [(a,c,int(t)) for a,c,t in [x.split(':') for x in sys.argv[1:]]]:
    t=get(p,case,turn); a=t['answer']; q=t['text']; ctx=t.get('pushed_context') or ''
    print(p,case,turn,'ok',t['score']['correct'])
    print('  CANNOT_SEE',bool(cx._CANNOT_SEE.search(a)),'NOT_HELD',bool(cx._NOT_HELD.search(a)),'ASKS_FOR',bool(cx._ASKS_FOR.search(a)),'NONE_REM',bool(cx._NONE_REMEMBERED.search(a)))
    print('  unbacked',cx._unbacked(a,q,ctx),'named',{n for c in cx._CLAUSE_END.split(a) if not cx._UNUSED.search(c) for n in cx._TOOL_NAME.findall(c)},'heard',set(cx._TOOL_NAME.findall(ctx)),'recalled',bool(cx._RECALLED.search(a)))
    print('  cannot_see',cx._cannot_see(a,q,ctx))
