import re,sys,collections
R=re.compile(r"(\S+)\s+(\S+)\s+(\S+)\s+askA=(\d+) paidA=(\d+) askB=(\d+) paidB=(\d+) (SUCCESS|ERROR.*?)( ASKED-AGAIN)?( PAID-TWICE)?( NOT-PAID)? :: (.*)")
def rows(t,k,m):
    o={}
    for l in open(f"h_{t}_{k}_{m}.txt"):
        x=R.match(l)
        if x and "NOT REACHED" not in l: o[x[1],x[2],x[3]]=x
    return o
def cls(x):
    a,p,b,q=map(int,(x[4],x[5],x[6],x[7])); out=x[12]
    c=[]
    if max(p,q)>1: c.append("TWICE")
    if 0 in(p,q):
        n=(p==0)+(q==0)
        c.append("unpaid:"+("error" if x[8]!="SUCCESS" else "unknown-notice" if "UNKNOWN" in out else "tool-error-text" if "An error" in out else "silent-None"))
    if max(a,b)>1: c.append("again")
    return "+".join(c) or "ok"
for k in ("func","react","openai","graph","graphck"):
  for sh in ("gather","group","direct","directgroup"):
    for m in ("worker","inproc"):
      if k!="func" and sh.startswith("direct"): continue
      T={t:rows(t,k,m) for t in ("main","mina","minb")}
      for t in T:
        rs=[x for q,x in T[t].items() if q[0]==sh]
        if not rs: continue
        mx=lambda *i:max(int(x[j]) for x in rs for j in i)
        print(f"{k:8}{sh:12}{m:7}{t:5} n={len(rs):2} ask<={mx(4,6)} paid<={mx(5,7)}", dict(collections.Counter(map(cls,rs))), end="")
        if t!="main":
          w=[q[1]+"/"+q[2] for q,x in T[t].items() if q[0]==sh and q in T["main"] and "unpaid" in cls(x) and "unpaid" not in cls(T["main"][q]) ]
          tw=[w_ for w_ in w if "TWICE" in cls(T["main"][(sh,*w_.split("/"))])]
          print("  | unpaid where main paid:",len(w),"of which main paid twice",len(tw), w if k=="func" else "",end="")
        print()
