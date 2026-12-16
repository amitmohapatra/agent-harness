import json,gzip,sys
OUT='/home/user/a2a-handoff/handoff/a2a/out/'
rows=json.load(open('rows.json'))
lo,hi=int(sys.argv[1]),int(sys.argv[2])
full='full' in sys.argv
for i in range(lo,hi):
    r=rows[i]
    with gzip.open(OUT+r['process']+'/run.jsonl.gz','rt') as f:
        rec=[json.loads(l) for l in f]; rec=[x for x in rec if x['case']==r['case']][-1]
    print(f"\n##### {i} {r['adapter']} {r['process']} {r['case']} turn {r['turn']}")
    for t in rec['turns']:
        if str(t['turn'])!=r['turn'] and not full:
            print(f"  (t{t['turn']} {t['status']} ok={t.get('score',{}).get('correct')}) U: {t['text'][:150]}")
            continue
        e=t.get('expect') or {}
        print(f"  >> t{t['turn']} U: {t['text'][:500]}")
        print('  CALLS:',json.dumps([(c['tool'],c['args']) for c in t['calls']])[:1200])
        print('  ANS:',t['answer'][:1500].replace('\n',' / '))
        print('  EXPECT:',json.dumps({k:v for k,v in e.items() if v not in ('',[],None,False,0.0,{})})[:900])
        print('  SCORE:',json.dumps(t.get('score')))
        bad=[c for c in t.get('checks',[]) if not c.get('ok')]
        if bad: print('  CHECKS:',json.dumps(bad)[:800])
        for k in ['paused','warnings','limits','files','kept','happened']:
            if t.get(k): print(f'  {k}:',json.dumps(t[k])[:400])
