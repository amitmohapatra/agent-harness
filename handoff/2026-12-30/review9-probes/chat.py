"""Seeded chats on one engine (unchanged): run on two trees, dumps compared with cmpj.py.
PHASES: one step a process (rolling upgrades), state on disk; else a whole chat in this process."""
import asyncio, contextlib, json, os, pickle, random, uuid, dataclasses
from pathlib import Path
from claude_agent_sdk import ClaudeAgentOptions
import rdiff
from rdiff import st, reset, install, quiet
from trellis import Harness, Settings, tool, Runtime
from trellis.contracts import RunStatus
from trellis.harness.journal import Journal
from trellis.harness.runs import LocalRuns
from tests.support.arm import arm
from tests.support.adapters import ARMS, options_of
CLI=str(Path(__import__("tests").__file__).parent/"support"/"fake_claude_cli.py")
@tool(side_effects="irreversible")
def pay(amount:int)->str:
    """Pay an invoice."""
    st.fx.append(("pay",amount)); return f"paid {amount}"
@tool(side_effects="read")
def look(n:int)->str:
    """Look."""
    st.fx.append(("look",n)); return f"{n} units"
@tool(side_effects="read")
def big(n:int)->str:
    """A big table."""
    st.fx.append(("big",n)); return json.dumps([{"sku":f"S{n}-{i}","units":i*n,"note":"x"*30} for i in range(900)])
TOOLS=[pay,look,big]
KINDS=["ok","ok","pay","pay","leave","reject","cancel","fail","bg","big","ask"]
def script(kind,n):
    s=[]
    if kind in("pay","leave","reject","cancel"): s=[{"tool":"pay","args":{"amount":n}}]
    if kind=="ok": s=[{"tool":"look","args":{"n":n}}]
    if kind=="big": s=[{"tool":"big","args":{"n":n}}]
    if kind=="fail": s=[{"tool":"look","args":{"n":n}}]
    if kind=="bg": s=[{"background":{"id":f"t{n}","agent":"researcher","prompt":"research"}}]
    return s+[{"text":"heard: {heard}"}]
async def claude(h,tmp,kind,n,shape):
    rec=tmp/f"cli-{n}.json"; (tmp/"tasks").mkdir(exist_ok=True)
    env={"FAKE_CLAUDE_TURNS":json.dumps([script(kind,n)]*30),"FAKE_CLAUDE_RECORD":str(rec),"FAKE_CLAUDE_SESSIONS":str(tmp/f"home{n}"),"FAKE_CLAUDE_BUILTINS":str(tmp/f"b{n}.jsonl"),"FAKE_CLAUDE_TASKS":str(tmp/"tasks")}
    kw={}
    if kind=="fail": env["FAKE_CLAUDE_COST"]="0.02"; kw["max_budget_usd"]=0.01
    o=ClaudeAgentOptions(cli_path=CLI,env=env,sandbox={"enabled":True,"allowUnsandboxedCommands":False},**kw)
    if shape=="child":
        kid=arm(h.wrap(o,id="kid"),TOOLS)
        async def lead(input,agent:Runtime):
            r=await kid.run(input,user="ada",thread="t"); return f"{r.status} {r.answer}"
        return h.wrap(lead,id="desk"),rec
    return arm(h.wrap(o,id="desk"),TOOLS),rec
async def step(runs,tmp,meta,rnd,shape,mem=None,servers=None):
    n=meta["n"]=meta["n"]+1; out=meta["out"]; kind=rnd.choice(KINDS)
    if kind=="bg" and shape!="turns": kind="ok"
    reuse=servers and rnd.random()<.5
    if reuse: kind,h,a,rec=servers[-1]
    else:
        h=await Harness(config=Settings(host_execution="allow"),runs=runs,memory=mem and mem.client()).__aenter__()
        a,rec=await claude(h,tmp,kind,n,shape)
        if servers is not None: servers.append((kind,h,a,rec))
    try:
        for f in meta["bg"][:]:   # a background task of an earlier turn ends now
            if rnd.random()<.5: (tmp/"tasks"/f"{f}.done").write_text(f"market {f}"); meta["bg"].remove(f); await asyncio.sleep(.6)
        if meta["left"] and rnd.random()<.6:   # an earlier turn's question answered, on this server
            rid=meta["left"].pop(0); d=rnd.choice(["approve","reject"])
            try: r=await a.resume(rid,d,reviewer="ada"); out.append(["late",d,str(r.status),str(r.answer),str(r.error and r.error.code)])
            except Exception as e: out.append(["late raised",type(e).__name__,str(e)[:200]])
        r=await a.run(f"question {n}",user="ada",thread="t"); out.append(["turn",kind,bool(reuse),str(r.status),str(r.answer),str(r.error and (r.error.code,r.error.message))])
        if kind=="bg": meta["bg"].append(f"t{n}")
        if r.status is RunStatus.PAUSED:
            if kind=="leave": meta["left"].append(r.run_id)
            else:
                d={"pay":"approve","reject":"reject","cancel":"cancel"}.get(kind,"approve")
                r=await a.resume(r.run_id,d,reviewer="ada"); out.append(["answered",d,str(r.status),str(r.answer)])
        if rec.exists():
            x=json.loads(Path(str(rec)+".turns").read_text().splitlines()[-1]); S=meta["ses"]
            num=lambda s:None if not s else S.setdefault(s,f"s{len(S)}")
            out.append(["cli",num(x["resume"]),num(x["session"]),x["materialised"],x["context"],str(x["prompt"]),x["earlier"],"--fork-session" in x["argv"]])
        await h.writes.drain()
    finally:
        if servers is None: await h.__aexit__(None,None,None)
async def finals(runs):
    res=[]
    with quiet():
        async for s in runs.iterate(tenant="default"):
            r=await runs.get(s.run_id); j=None
            if r.checkpoint: j=json.loads(json.dumps((await Journal.read(r.checkpoint,runs.artifacts,tenant=r.tenant_id)).dump(),default=str))
            res.append([r.agent_id,str(r.status),str(r.output),r.attempt,str(r.error and r.error.code),j])
    return res
