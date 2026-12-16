import json,gzip,sys
p=sys.argv[1]
want=set(sys.argv[2:])
with gzip.open(f'/home/user/a2a-handoff/handoff/a2a/out/{p}/run.requests.jsonl.gz','rt') as f:
    seen=set()
    for l in f:
        r=json.loads(l)
        if want and r['case'] not in want: continue
        for m in r['messages']:
            c=m.get('content'); c=c if isinstance(c,str) else json.dumps(c)
            if m['role']=='tool' and 'ask_user was not run' in c:
                k=(r['case'],r.get('turn'))
                if k not in seen: seen.add(k); print(k, c[:160])
