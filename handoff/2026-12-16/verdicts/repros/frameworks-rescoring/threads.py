import json,gzip,sys
proc,case=sys.argv[1],sys.argv[2]
with gzip.open(f'/home/user/a2a-handoff/handoff/a2a/out/{proc}/run.jsonl.gz','rt') as f:
    for l in f:
        r=json.loads(l)
        if r['case']==case:
            for t in r['turns']:
                print('  t',t['turn'],'thread',t['thread'],'user',t['user'][-14:],'ok',t.get('score',{}).get('correct'),'calls',[c['tool'] for c in t['calls']],'|',t['text'][:90])
                print('     ctx:',(t.get('pushed_context') or '')[:400].replace('\n',' / '))
