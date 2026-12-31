"""One step of each case per phase, each phase on the tree the driver picks: roll.sh"""
import json, os, pickle, random, contextlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
import pytest
import rdiff
from rdiff import *
ROOT=Path(os.environ.get("ROLL","/tmp/rev7/roll/x")); PH=int(os.environ.get("PHASE","0"))
E=os.environ["EN"].split(",") if "EN" in os.environ else ["function","nested3","par-children","react","react-sub","deepagents","openai_agents","oai-astool","oai-handoff","middleware","claude_agent_sdk","kimi"]
OWN={"_payloads","_payload_root","_lock","artifacts","schedules","path","_depth"}
@pytest.mark.parametrize("seed",[int(os.environ["ONLY"])])
@pytest.mark.parametrize("engine",E)
async def test_step(engine,seed,monkeypatch):
    d=ROOT/f"{engine}-{seed}"; (d/"work").mkdir(parents=True,exist_ok=True); (d/"pl").mkdir(exist_ok=True)
    meta=json.loads((d/"m.json").read_text()) if (d/"m.json").exists() else {"out":[],"fx":[],"id":None,"turn":0,"hist":[]}
    base=random.Random(f"{seed}"); rnd=random.Random(f"{seed}.{len(meta['hist'])}"); reset(); st.fx=[tuple(x) for x in meta["fx"]]
    from trellis.harness.governance import decision
    if base.random()<.5: monkeypatch.setitem(decision.ACTIONS,"write",decision.Action.ANNOUNCE)
    install(monkeypatch); runs=LocalRuns(payload_root=d/"pl")
    if (d/"s.pkl").exists(): vars(runs).update(pickle.loads((d/"s.pkl").read_bytes()))
    plans=[]; n=0
    for _ in range(3):
        p=[]
        for _ in range(base.randint(2,4)): n+=1; t=base.choice(["pay","pay","book","look","which"]); p.append((t,{"n" if t in("look","which") else "amount":n}))
        plans.append(p)
    if meta["turn"]>=3: return
    out=meta["out"]; plan=plans[meta["turn"]]; queued=True
    st.dead=False; meta["hist"].append(0)
    cm=Harness(config=Settings(host_execution="allow"),runs=runs); h=await cm.__aenter__(); a=await build(engine,h,d/"work",plan)
    try:
        if meta["id"] is None: meta["id"]=(await a.start(f"turn {meta['turn']}",user="ada",thread="t")).id
        rec=await runs.get(meta["id"])
        if rec.status is RunStatus.PAUSED:
            i=rec.awaiting; q=i.tool_call is None; dd="answer" if q else rnd.choice(["approve","approve","reject"])
            r=await a.resume(meta["id"],dd,answer="ans" if q else None,reviewer="ada"); out.append([i.question,dd,str(r.status)])
        rec=await runs.get(meta["id"])
        if rec.status is RunStatus.RUNNING: runs._leases[rec.run_id]=("w",datetime.now(UTC)-timedelta(seconds=1))
        c=await runs.claim("w%d"%len(out),["desk"])
        if c:
            if rnd.random()<.4 and engine not in("claude_agent_sdk","kimi"):
                st.after=rnd.random()<.5
                if rnd.random()<.6: st.tool_in=rnd.randint(0,2)
                else: st.store_in=rnd.randint(1,5)
            try: r=await a.execute(Job(record=c.run,worker_id="w%d"%len(out),lease_seconds=60,store=runs)); out.append(["exec",str(r.status),str(r.answer),str(r.error and r.error.code)])
            except BaseException as e: out.append(["exec raised",type(e).__name__,str(e)[:100] if not isinstance(e,Crash) else ""])
    except Exception as e: out.append(["RAISED",type(e).__name__,str(e)[:200]])
    finally:
        with contextlib.suppress(BaseException): await cm.__aexit__(None,None,None)
    st.live=False
    rec=await runs.get(meta["id"])
    meta["kids"]=[[s_.agent_id,str(s_.status),str((await runs.get(s_.run_id)).error)[:300]] async for s_ in runs.iterate(tenant="default")]
    if rec.final: out.append(["end",str(rec.status),str(rec.output),str(rec.error and rec.error.code)]); meta["turn"]+=1; meta["id"]=None
    elif rec.checkpoint and rec.status is RunStatus.PAUSED:
        j=await Journal.read(rec.checkpoint,runs.artifacts,tenant=rec.tenant_id); x=j.dump(); meta.setdefault("eng",[]).append([x.get("engine"),x.get("engines")])
    open(os.environ["OPSF"],"a").write(" ".join(st.calls)+f" | store_in={st.store_in} tool_in={st.tool_in} dead={st.dead} after={st.after}\n"+json.dumps([[d.get("prefixes"),d.get("engines"),len(d.get("children",{})),len(json.dumps(d))] for d in st.dumps])[:1500]+"\n")
    meta["fx"]=st.fx; (d/"m.json").write_text(json.dumps(meta,default=str))
    (d/"s.pkl").write_bytes(pickle.dumps({k:v for k,v in vars(runs).items() if k not in OWN|{"_payload_root"}}))
