"""Random differential of an unchanged engine: run on head and base, same seeds, compare dumps.
  ENGDIFF_OUT=dir SEEDS=a:b ENGINES=x,y  run.sh head /tmp/rev7/t/test_rdiff.py ; cmp.py dirA dirB"""
import asyncio, contextlib, inspect, json, os, random, re, base64
from datetime import UTC, datetime, timedelta
from pathlib import Path
from agents import SQLiteSession, Agent as OAgent, handoff
from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm, native_tools
from tests.support.planned import PlannedChat, PlannedModel, FINAL
from trellis import Harness, ReAct, Settings, Runtime, tool, current
from trellis.contracts import RunStatus
from trellis.harness.journal import Journal
from trellis.harness.runs import LocalRuns
from trellis.runs import Job

class Crash(BaseException): pass
class S: pass
st=S()
def reset():
    st.fx=[]; st.dead=False; st.tool_in=None; st.store_in=None; st.after=False; st.calls=[]; st.dumps=[]; st.live=True
def point(kind, when):
    if st.dead: raise Crash("dead")
    if kind=="tool" and st.tool_in is not None and st.after==(when=="after"):
        st.tool_in-=1
        if st.tool_in<0: st.tool_in=None; st.dead=True; raise Crash("tool")
@tool(side_effects="irreversible")
def pay(amount: int) -> str:
    """Pay an invoice."""
    point("tool","before"); st.fx.append(("pay",amount)); point("tool","after"); return f"paid {amount}"
@tool(side_effects="write")
def book(amount: int) -> str:
    """Book an amount."""
    point("tool","before"); st.fx.append(("book",amount)); point("tool","after"); return f"booked {amount}"
@tool(side_effects="read")
def look(n: int) -> str:
    """Look at the stock."""
    point("tool","before"); st.fx.append(("look",n)); point("tool","after"); return f"{n} units"
@tool(side_effects="read")
async def which(n: int) -> str:
    """Ask which one."""
    r=current(); a=str(await r.ask(f"Which one {n}?")); st.fx.append(("which",n,a)); return a
TOOLS=[pay,book,look,which]
def fnagent(plan):
    async def follow(input, agent: Runtime):
        rs=[str(await agent.tools.call(n, **a)) for n,a in plan]
        return "Done. "+(rs[-1] if rs else "")
    return follow
def par(plan):
    async def follow(input, agent: Runtime):
        rs=await asyncio.gather(*[agent.tools.call(n, **a) for n,a in plan], return_exceptions=False)
        return "Done. "+" ".join(map(str,rs))
    return follow
def split(plan): 
    m=(len(plan)+1)//2; return plan[:m],plan[m:]
async def build(engine,h,tmp,plan):
    if engine=="function": return arm(h.wrap(fnagent(plan),id="desk"),TOOLS)
    if engine=="fn-par": return arm(h.wrap(par(plan),id="desk"),TOOLS)
    if engine in("nested","nested3","par-children","catching"):
        a,b=split(plan)
        k1=arm(h.wrap(fnagent(a),id="child"),TOOLS); 
        k2=arm(h.wrap(ReAct("You work.",PlannedChat(b)),id="child2"),TOOLS)
        async def lead(input, agent: Runtime):
            if engine=="par-children":
                r=await asyncio.gather(k1.run(input,user="ada"),k2.run(input,user="ada"))
            else:
                r=[await k1.run(input,user="ada"),await k2.run(input,user="ada")]
            return " | ".join(f"{x.status}:{x.answer}" for x in r)
        a=h.wrap(lead,id="desk" if engine!="nested3" else "mid")
        if engine=="nested3":
            async def top(input, agent: Runtime):
                r=await a.run(input,user="ada"); return f"{r.status}:{r.answer} "+str(await agent.tools.call("look",n=99))
            a=arm(h.wrap(top,id="desk"),TOOLS)
        return a
    if engine in("react-sub","deep-sub"):
        a,b=split(plan)
        kid=arm(h.wrap(fnagent(a),id="child"),TOOLS)
        kid2=arm(h.wrap(ReAct("Kid.",PlannedChat(b)),id="child2"),TOOLS)
        model=PlannedChat([("child",{"message":"go"}),("look",{"n":7}),("child2",{"message":"go2"})])
        return h.wrap(ReAct("Lead.",model,subagents=[kid,kid2],tools=TOOLS),id="desk")
    if engine=="oai-astool":
        a,b=split(plan)
        inner=OAgent(name="inner",model=PlannedModel(a),tools=await native_tools(h,*TOOLS,framework="openai_agents"))
        outer=OAgent(name="outer",model=PlannedModel([("ask_inner",{"input":"go"}),*b]),tools=[inner.as_tool("ask_inner","asks inner")])
        return arm(h.wrap(outer,id="desk"),TOOLS)
    if engine=="oai-handoff":
        nt=await native_tools(h,*TOOLS,framework="openai_agents")
        m=PlannedModel([("transfer_to_billing",{}),*plan])
        bill=OAgent(name="billing",model=m,tools=nt)
        return arm(h.wrap(OAgent(name="desk",model=m,handoffs=[handoff(bill)]),id="desk"),TOOLS)
    if engine=="oai-session":
        t,g=await ARMS["openai_agents"](h,TOOLS,tmp,plan,seen=[])
        return arm(h.wrap(t,id="desk"),g)
    if engine=="swarm":
        from tests.integration.test_react_handoffs import team
        s,_,_=team(h,[("transfer_to_billing",{})],[("refund",{"order":"o1"})]); return s
    t,g=await ARMS[engine](h,TOOLS,tmp,plan,seen=[])
    return arm(h.wrap(t,id="desk",framework_options=options_of(t),rewindable=(engine=="react" and len(plan)%2==0)),g)
def install(mp):
    async def inline(f,*a,**k): return f(*a,**k)
    mp.setattr(asyncio,"to_thread",inline)
    import trellis.harness.runtime as rt
    mp.setattr(rt,"PROGRESS_SECONDS",0.0)
    for n,f in inspect.getmembers(LocalRuns):
        if n.startswith("_") or not inspect.iscoroutinefunction(f): continue
        def mk(n,f):
            async def w(self,*a,**k):
                if not st.live: return await f(self,*a,**k)
                if st.dead: raise Crash("dead")
                st.calls.append(n)
                hit=False
                if st.store_in is not None and n in("heartbeat","pause","finish","start","append_events"):
                    st.store_in-=1; hit=st.store_in<0
                    if hit: st.store_in=None
                if hit and not st.after: st.dead=True; raise Crash("store")
                r=await f(self,*a,**k)
                if hit: st.dead=True; raise Crash("store")
                return r
            return w
        mp.setattr(LocalRuns,n,mk(n,f))
    d=Journal.dump
    def dump(self,*a,**k):
        r=d(self,*a,**k); 
        if st.live: st.dumps.append(json.loads(json.dumps(r,default=str)))
        return r
    mp.setattr(Journal,"dump",dump)
@contextlib.contextmanager
def quiet():
    st.live=False
    try: yield
    finally: st.live=True
async def scenario(engine,seed,tmp,mp):
    rnd=random.Random(f"{seed}"); reset(); 
    from trellis.harness.governance import decision
    if rnd.random()<.6: mp.setitem(decision.ACTIONS,"write",decision.Action.ANNOUNCE)
    install(mp); runs=LocalRuns(); out=[]
    aid="support" if engine=="swarm" else "desk"
    turns=rnd.choice([1,1,2,3]); queued=rnd.random()<.6 and engine!="oai-session"
    ro={"framework_options":{"session":SQLiteSession("s",tmp/"s.db")}} if engine=="oai-session" else {}
    n=0
    @contextlib.asynccontextmanager
    async def server(plan):
        cm=Harness(config=Settings(host_execution="allow"),runs=runs); h=await cm.__aenter__()
        try: yield await build(engine,h,tmp,plan)
        finally:
            with contextlib.suppress(BaseException): await cm.__aexit__(None,None,None)
    for turn in range(turns):
        plan=[]
        for _ in range(rnd.randint(1,4)):
            n+=1; t=rnd.choice(["pay","book","look","which","pay" ]); plan.append((t,{"n" if t in("look","which") else "amount":n if rnd.random()<.85 else 1}))
        out.append(["plan",plan]); run_id=None; attempts=0
        def arms():
            st.dead=False; st.tool_in=st.store_in=None
            if queued and rnd.random()<.45:
                st.after=rnd.random()<.5
                if rnd.random()<.5: st.tool_in=rnd.randint(0,3)
                else: st.store_in=rnd.randint(0,6)
        for step in range(14):
            async with server(plan) as a:
              for inner in range(rnd.choice([1,1,3])):
                st.dead=False; st.tool_in=st.store_in=None
                try:
                    if run_id is None:
                        q=f"turn {turn}"
                        if queued: run_id=(await a.start(q,user="ada",thread="t")).id; r=None
                        else:
                            r=await a.run(q,user="ada",thread="t",**ro); run_id=r.run_id
                    with quiet(): rec=await runs.get(run_id)
                    if rec.status is RunStatus.PAUSED:
                        i=rec.awaiting; asked=i.tool_call is None
                        c=rnd.random()
                        d=("cancel" if c<.08 else ("answer" if asked else ("reject" if c<.3 else "approve")))
                        out.append(["asked",i.question,d])
                        arms() if rnd.random()<.2 else None
                        r=await a.resume(run_id,d,answer=f"ans{step}{inner}" if d=="answer" else None,reviewer="ada")
                        out.append(["resumed",str(r.status),str(r.answer),str(r.error and (r.error.code,r.error.message))])
                    elif rec.status is RunStatus.RUNNING or rec.status is RunStatus.QUEUED:
                        if rec.status is RunStatus.RUNNING:
                            if run_id not in runs._leases: out.append(["stuck"]); break
                            runs._leases[run_id]=("w",datetime.now(UTC)-timedelta(seconds=1))
                        c=await runs.claim(f"w{step}{inner}",[aid])
                        if c is None: out.append(["noclaim"]); continue
                        arms(); attempts+=1
                        try:
                            r=await a.execute(Job(record=c.run,worker_id=f"w{step}{inner}",lease_seconds=60,store=runs))
                            out.append(["executed",str(r.status),str(r.answer),str(r.error and (r.error.code,r.error.message))])
                        except BaseException as e:
                            if isinstance(e,(KeyboardInterrupt,SystemExit)): raise
                            out.append(["exec raised",type(e).__name__,str(e)[:200]])
                    else: break
                except BaseException as e:
                    if isinstance(e,(KeyboardInterrupt,SystemExit)): raise
                    out.append(["raised",type(e).__name__,str(e)[:200]])
                if st.dead: break
            with quiet(): rec=await runs.get(run_id) if run_id else None
            if rec is not None and rec.final: break
        if rec is None: out.append(["none"]); continue
        out.append(["end",str(rec.status),str(rec.output),str(rec.error and (rec.error.code,rec.error.message)),rec.attempt])
        if rec.status in(RunStatus.RUNNING,RunStatus.PAUSED,RunStatus.QUEUED):
            with quiet(): await runs.cancel(run_id)
    with quiet(): 
        allr=[]
        async for s in runs.iterate(tenant="default"):
            rr=await runs.get(s.run_id); allr.append([rr.agent_id,str(rr.status),str(rr.output),rr.attempt,str(rr.error and rr.error.code), rr.parent_run_id is not None])
    objs=sum(1 for p in runs._payload_root.rglob("*") if p.is_file())
    def strip(j):
        e=[j.pop("engine",None),j.pop("waiting",None)]
        return e+[strip(c) for c in (j.get("children") or {}).values()]
    eng=[strip(d) for d in st.dumps]
    return {"out":out,"fx":st.fx,"calls":st.calls,"objects":objs,"runs":allr,"journals":st.dumps},eng
