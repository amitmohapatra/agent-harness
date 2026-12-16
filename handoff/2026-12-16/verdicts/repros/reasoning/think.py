import json,gzip,sys,collections,statistics as st
OUT='/home/user/a2a-handoff/handoff/a2a/out/'
proc=sys.argv[1]
recs={}
for l in gzip.open(OUT+proc+'/run.jsonl.gz','rt'):
    r=json.loads(l)
    for t in r['turns']: recs[(r['case'],str(t['turn']))]=t['answer'] or ''
by=collections.defaultdict(list)
for l in gzip.open(OUT+proc+'/run.requests.jsonl.gz','rt'):
    q=json.loads(l); by[(q['case'],str(q['turn']))].append(q)
def vis(m):
    s=m.get('content') or ''
    if not isinstance(s,str):
        s=''.join(b.get('text','') for b in s if isinstance(b,dict) and b.get('type')=='text')
    for tc in m.get('tool_calls') or []:
        f=tc.get('function',tc); s+=f.get('name','')+json.dumps(f.get('arguments',''))
    return len(s)
first=[];later=[];final=[]
for k,qs in by.items():
    qs.sort(key=lambda q:q['call'])
    for i,q in enumerate(qs):
        ot=q.get('output_tokens')
        if ot is None: continue
        if i+1<len(qs):
            nxt=qs[i+1]['messages']; a=[m for m in nxt if m['role']=='assistant']
            v=vis(a[-1]) if a else 0
        else: v=len(recs.get(k,''))
        ratio=ot/max(1,v/3.6)
        (first if i==0 else later).append(ratio)
        if i==len(qs)-1 and i>0: final.append(ratio)
f=lambda x:(len(x),round(st.median(x),2) if x else None)
print(proc,'first-call',f(first),'later-calls',f(later),'final-after-tools',f(final))
