import json,glob,sys,re,base64,collections,os
a,b=sys.argv[1:3]; V=len(sys.argv)>3
def txt(s):
    s=re.sub(r"(run_|fc_|art_|msg_|call_|toolu_|tool_|sess|resp_|int_|conv_|lc_run--|msg-|session_)[0-9a-zA-Z-]{6,}(_\d+)*",r"\1ID",s)
    s=re.sub(r"\d{4}-\d\d-\d\d[T ][\d:.]+( UTC|\+00:00|Z)?","TIME",s)
    s=re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}","UUID",s)
    s=re.sub(r"\b[0-9a-f]{16,64}\b","HEX",s); s=re.sub(r"0\.\d{17,}","RND",s); s=re.sub(r"127\.0\.0\.1:\d+","HOST",s)
    s=re.sub(r"(cli|kimi)-[0-9a-f]{6}","CLI",s); s=re.sub(r"sandbox-local-\w+","SBX",s); s=re.sub(r"\d\d:00-\d\d:59","HOUR",s); return s
D={"checksum","sha256","size","seconds","duration_ms","spent_ms","size_bytes","latency_ms","began","at","ts","timestamp","created","created_at","started_at"}
def n(x):
    if isinstance(x,list):
        if len(x)==2 and x[0]=="msgpack" and isinstance(x[1],str):
            raw=base64.b64decode(x[1]+"==").decode("latin1"); return ["msgpack",[txt(t) for t in re.findall(r"[ -~]{5,}",raw)]]
        return [n(i) for i in x if not(isinstance(i,dict) and i.get("type")=="progress")]
    if isinstance(x,dict):
        if x.get("$","")=="bytes": return "BYTES"
        r={}
        for k,v in x.items():
            if k in D or k in ("engine","engines"): continue
            k=txt(k)
            r.setdefault(k,[]).append(n(v))
        return {k:sorted(v,key=lambda z:json.dumps(z,sort_keys=True)) for k,v in r.items()}
    if isinstance(x,float): return "F" if x!=int(x) else x
    if isinstance(x,str) and len(x)>60 and re.fullmatch(r"[A-Za-z0-9+/]+=*",x):
        raw=base64.b64decode(x+"==").decode("latin1"); return [txt(t) for t in re.findall(r"[ -~]{5,}",raw)]
    return txt(x) if isinstance(x,str) else x
tot=collections.Counter(); bad=collections.Counter(); st=collections.Counter()
for f in sorted(glob.glob(f"{a}/*.json")):
    e,sd=os.path.basename(f)[:-5].rsplit("-",1); g=f.replace(a,b)
    if not os.path.exists(g): print("missing",g); continue
    x=json.load(open(f)); y=json.load(open(g)); tot[e]+=1; why=[]
    for r in x["out"]: st[r[0]]+=1
    for k in x:
        p,q=n(x[k]),n(y[k])
        if k=="runs": p=sorted(map(str,p)); q=sorted(map(str,q))
        if k=="journals" and p!=q:   # final journals only when intermediates are timing
            pass
        if p!=q:
            s,t=json.dumps(p,sort_keys=True),json.dumps(q,sort_keys=True); bad[e,k]+=1
            i=next((i for i,(c,d) in enumerate(zip(s,t)) if c!=d),min(len(s),len(t)))
            why.append(k+": "+s[max(0,i-100):i+80]+" ||| "+t[max(0,i-20):i+80])
    if why and V: print(e,sd,*why,sep="\n   ")
print(dict(tot)); print("different:",dict(bad)); print("steps:",dict(st))
