import json,gzip,sys,os
OUT='/home/user/a2a-handoff/handoff/a2a/out/'
proc,case,turn=sys.argv[1],sys.argv[2],sys.argv[3]
suffix=proc.split('-r10-')[1]; suite=proc.split('-')[0]
for a in ['react','react-deep','langgraph','deepagents','openai','graph']:
    p=f'{suite}-{a}-r10-{suffix}'
    if not os.path.exists(OUT+p): continue
    with gzip.open(OUT+p+'/run.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['case']==case:
                t=[t for t in r['turns'] if str(t['turn'])==turn][0]
                print(f"{a:11} ok={t.get('score',{}).get('correct')} calls={[c['tool'] for c in t['calls']]} | {t['answer'][:int(sys.argv[4]) if len(sys.argv)>4 else 160]!r}")
