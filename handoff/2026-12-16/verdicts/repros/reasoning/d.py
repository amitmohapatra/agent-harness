import json,gzip,sys,os
OUT='/home/user/a2a-handoff/handoff/a2a/out/'
proc,case,turn=sys.argv[1],sys.argv[2],sys.argv[3]
mode=sys.argv[4] if len(sys.argv)>4 else 'rec'
lim=int(sys.argv[5]) if len(sys.argv)>5 else 4000
def rec():
    for l in gzip.open(OUT+proc+'/run.jsonl.gz','rt'):
        r=json.loads(l)
        if r['case']==case: return r
r=rec() if mode=='rec' else None
if mode=='rec':
    for t in r['turns']:
        if str(t['turn'])!=turn: continue
        print('TEXT:',t['text']); print('STATUS',t['status'],'warn',t['warnings'],'limits',t['limits'],'mc',t['model_calls'])
        print('PUSHED:',(t.get('pushed_context') or '')[:lim])
        for c in t['calls']: print('CALL',c['tool'],json.dumps(c['args'])[:600],c['status'])
        print('ANSWER:',(t['answer'] or '')[:lim])
        print('EXPECT:',json.dumps(t['expect'])[:2500])
        print('SCORE:',json.dumps(t['score'])[:800])
        print('CHECKS:',json.dumps([c for c in t['checks'] if not c.get('ok')])[:1500])
        print('FILES',t.get('files'),'KEPT',str(t.get('kept'))[:300])
    sys.exit()
p=OUT+proc+'/run.requests.jsonl.gz'
reqs=[json.loads(l) for l in gzip.open(p,'rt') if json.loads(l).get('case')==case and (turn=='-' or str(json.loads(l).get('turn'))==turn)]
print('NREQ',len(reqs),[ (q['call'],q.get('finish_reason')) for q in reqs])
call=int(sys.argv[6]) if len(sys.argv)>6 else -1
q=reqs[call]
print('TOOLS:',[t.get('name') or (t.get('function') or {}).get('name') for t in q.get('tools',[])])
for i,m in enumerate(q['messages']):
    c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'],ensure_ascii=False)
    extra={k:v for k,v in m.items() if k not in('role','content')}
    print(f'--[{i}]',m['role'],json.dumps(extra,ensure_ascii=False)[:600] if extra else '',':',c[:lim])
