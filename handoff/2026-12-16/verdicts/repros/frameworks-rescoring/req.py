import json,gzip,sys
OUT='/home/user/a2a-handoff/handoff/a2a/out/'
proc,case=sys.argv[1],sys.argv[2]
turn=(sys.argv[3] or None) if len(sys.argv)>3 else None
mode=sys.argv[4] if len(sys.argv)>4 else 'summary'
with gzip.open(OUT+proc+'/run.requests.jsonl.gz','rt') as f:
    for l in f:
        r=json.loads(l)
        if r.get('case')!=case: continue
        if turn is not None and str(r.get('turn'))!=turn: continue
        print('=== turn',r.get('turn'),'call',r.get('call'),[k for k in r if k not in('messages','tools')])
        print('TOOLS:',[t['name'] for t in r.get('tools',[])])
        if mode=='full':
            for m in r['messages']:
                c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
                print('--',m['role'],':',c[:int(sys.argv[5]) if len(sys.argv)>5 else 3000])
        elif mode=='tools':
            for t in r['tools']: print('##',t['name'],':',t.get('description','')[:1500], json.dumps(t.get('input_schema'))[:800])
        else:
            m=r['messages'][-1]; c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
            print('LAST',m['role'],c[:600])
