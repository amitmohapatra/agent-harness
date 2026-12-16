import runpy, sys, json
import anthropic.resources.messages as m
n=[0]
def dump(kw):
    n[0]+=1
    if n[0]>2: return
    s=kw.get("system")
    out=[(len(b.get("text","")), b.get("cache_control"), b.get("text","")[:70], b.get("text","")[-70:]) for b in s] if isinstance(s,list) else (type(s).__name__, len(s or ""))
    print("SYSTEM", json.dumps(out), file=sys.stderr)
async def create(self, **kw):
    dump(kw); raise RuntimeError("stop")
m.AsyncMessages.create = create
def stream(self, **kw):
    dump(kw); raise RuntimeError("stop")
m.AsyncMessages.stream = stream
sys.argv=["complex"]+sys.argv[1:]
runpy.run_module("benchmark.cost.complex", run_name="__main__")
