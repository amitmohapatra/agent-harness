import json,gzip,sys,os
OUT='/home/user/a2a-handoff/handoff/a2a/out/'
rows=json.load(open('rows.json'))
os.makedirs('rows',exist_ok=True)
cache={}
def load(p):
    if p not in cache:
        recs={}
        with gzip.open(OUT+p+'/run.jsonl.gz','rt') as f:
            for l in f:
                r=json.loads(l); recs.setdefault(r['case'],[]).append(r)
        cache[p]=recs
    return cache[p]
for i,r in enumerate(rows):
    recs=load(r['process']).get(r['case'],[])
    o=open(f'rows/{i:03d}.txt','w')
    o.write(json.dumps({k:r[k] for k in ['adapter','suite','category','case','turn','process','status','error','checks_failed']})+'\n')
    o.write(f'n_records={len(recs)}\n')
    if not recs: continue
    rec=recs[-1]
    if r['suite']=='complex':
        for t in rec['turns']:
            mark='>>>' if str(t['turn'])==r['turn'] else '   '
            o.write(f"{mark} TURN {t['turn']} thread={t['thread']} status={t['status']} err={t['error']}\n USER: {t['text']}\n")
            o.write(' CALLS: '+json.dumps([(c['tool'],c['args'],c['status']) for c in t['calls']])[:3000]+'\n')
            o.write(' ANSWER: '+t['answer'][:2500]+'\n')
            o.write(' EXPECT: '+json.dumps(t.get('expect'))[:2500]+'\n')
            o.write(' SCORE: '+json.dumps(t.get('score'))+'\n')
            o.write(' CHECKS: '+json.dumps([c for c in t.get('checks',[]) if not c.get('ok')])[:2000]+'\n')
            for k in ['paused','approved','warnings','limits','files','kept','happened','native','memory_calls']:
                if t.get(k): o.write(f' {k.upper()}: '+json.dumps(t[k])[:1500]+'\n')
    else:
        d=dict(rec); 
        o.write(json.dumps(d,indent=1)[:12000]+'\n')
