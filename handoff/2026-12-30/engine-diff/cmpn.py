import json,glob,sys,re,base64,collections
a,b=sys.argv[1:3]
def txt(s):
    s=re.sub(r"(run_|fc_|art_|msg_|call_|toolu_|tool_|sess)[0-9a-zA-Z]{6,}(_\d+)?",r"\1ID",s)
    s=re.sub(r"\d{4}-\d\d-\d\d[T ][\d:.]+( UTC|\+00:00|Z)?","TIME",s)
    s=re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}","UUID",s)
    s=re.sub(r"\b[0-9a-f]{16,64}\b","HEX",s); s=re.sub(r"0\.\d{17,}","RND",s)
    s=re.sub(r"sandbox-local-\w+","SBX",s); s=re.sub(r"\d\d:00-\d\d:59","HOUR",s); return s
def n(x):
    if isinstance(x,list):
        if len(x)==2 and x[0]=="msgpack" and isinstance(x[1],str):
            raw=base64.b64decode(x[1]+"==").decode("latin1")
            return ["msgpack",[txt(t) for t in re.findall(r"[ -~]{5,}",raw)]]
        return [n(i) for i in x if not(isinstance(i,dict) and i.get("type")=="progress")]
    if isinstance(x,dict):
        if x.get("$","")=="bytes": return "BYTES"
        return {txt(k):n(v) for k,v in x.items() if k not in("checksum","sha256","size","seconds","duration_ms","spent_ms","size_bytes")}
    return txt(x) if isinstance(x,str) else x
eq=0;bad=collections.Counter();eng=0
for f in sorted(glob.glob(f"{a}/*.json")):
    x=json.load(open(f)); y=json.load(open(f.replace(a,b))); why=[]
    for k in x:
        p,q=x[k],y[k]
        if k=="calls": p=[c for c in p if c!="heartbeat"];q=[c for c in q if c!="heartbeat"]
        if k=="journals": p=[n(json.loads(i)) for i in p];q=[n(json.loads(i)) for i in q]
        if p!=q:
            why.append(k); s,t=json.dumps(p,sort_keys=True),json.dumps(q,sort_keys=True)
            i=next((i for i,(c,d) in enumerate(zip(s,t)) if c!=d),min(len(s),len(t)))
            why.append(s[max(0,i-60):i+50]+" ||| "+t[max(0,i-10):i+50])
    if why: print(f.split("/")[1],why)
    else: eq+=1
print("equal",eq)
