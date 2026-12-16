import json,gzip,sys
OUT='/home/user/a2a-handoff/handoff/a2a/out/'
proc,case=sys.argv[1],sys.argv[2]
for l in gzip.open(OUT+proc+'/run.jsonl.gz','rt'):
    r=json.loads(l)
    if r['case']!=case: continue
    if 'turns' in r: continue
    for k,v in r.items():
        print(k,':',json.dumps(v,ensure_ascii=False)[:3000])
    print('------')
