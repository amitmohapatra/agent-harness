import json,glob,collections,sys
def k(o): return json.dumps(o,default=str)
for other in sys.argv[2:]:
    same=diff=0; n=collections.Counter()
    for f in sorted(glob.glob(f"roll/{sys.argv[1]}/*/m.json")):
        x=json.load(open(f)); y=json.load(open(f.replace(f"/{sys.argv[1]}/",f"/{other}/")))
        for o in x["out"]: n[o[0] if o[0] in("exec","exec raised","end","RAISED") else "answered"]+=1
        if sorted(map(k,x["fx"]))==sorted(map(k,y["fx"])) and k(x["out"])==k(y["out"]): same+=1
        else:
            diff+=1; print(other,f.split("/")[2]); 
            for a,b in zip(x["out"],y["out"]):
                if a!=b: print("   ",k(a)[:200],"|||",k(b)[:200]); break
    print(sys.argv[1],"vs",other,"same",same,"different",diff,dict(n))
