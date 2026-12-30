"""Targeted probes. run.sh <head|base> -q -s /tmp/rev7/t/test_probe.py"""
import asyncio, contextlib, logging, random
from datetime import UTC, datetime, timedelta
from pathlib import Path
import pytest
from agents import SQLiteSession
from tests.integration.test_react_async_subagent import Model
from tests.integration.test_react_background import PUBLISH, USER, _busy, _final, chatted, until, publish
from tests.integration.test_react_background_approval import Publisher, gated, started, waits
from tests.integration.test_fired_runs_everywhere import _read
from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm
from tests.support.models import ScriptedChat
from trellis import Harness, ReAct, Runtime, Settings, tool
from trellis.contracts import RunStatus
from trellis.harness import background
from trellis.harness.adapters.function import FunctionAdapter
from trellis.harness.journal import Journal
from trellis.harness.runs import LocalRuns
from trellis.runs import Job
fx=[]
@pytest.fixture(autouse=True)
def _r(): fx.clear()
@tool(side_effects="irreversible")
def pay(amount: int) -> str:
    """Pay an invoice."""
    fx.append(amount); return f"paid {amount}"
@tool(side_effects="read")
def look() -> str:
    """Look."""
    return "140 units"
def fn(plan, heard=None):
    async def follow(input, agent: Runtime):
        if heard is not None: heard.append(f"{agent.history} {input} {agent.context}")
        r=[str(await agent.tools.call(n,**a)) for n,a in plan]; return "Done. "+(r[-1] if r else "")
    return follow
def react(*turns): return ReAct("You work.",ScriptedChat(list(turns)))
def H(runs): return Harness(config=Settings(host_execution="allow"),runs=runs)
async def st(runs,rid):
    r=await runs.get(rid); return (str(r.status), r.last_resolution and str(r.last_resolution.decision), str(r.output), r.error and r.error.code, r.attempt)

# ---- B: background task whose own engine changed, on a REAL restart
@pytest.mark.parametrize("busy",[True,False])
@pytest.mark.parametrize("after",["same","other"])
async def test_bg(after,busy,monkeypatch,caplog):
    if busy: monkeypatch.setattr(background,"idle",_busy)
    runs=LocalRuns(); log=[]
    def chat(h,model,kid):
        w=arm(h.wrap(kid,id="publisher"),[publish]); 
        return h.wrap(ReAct("You help.",model,subagents=[w]),id="chat")
    async def pub(input, agent: Runtime): 
        """Publish a report."""
        return f"DONE: {await agent.tools.call(publish,topic=input)}"
    pubr=lambda: react(("publish",{"topic":"tides"}),"DONE react")
    async with H(runs) as h:
        a=chat(h,Model(turns=[PUBLISH,"Started.",*["Noted."]*9]),pub)
        first=await chatted(a,"publish the tides report"); log.append(("first",str(first.status)))
        [task]=[c async for c in runs.iterate(agent_id="publisher")]
        async def paused(): return (await runs.get(task.run_id)).status is RunStatus.PAUSED
        await until(paused); await asyncio.sleep(.3)
        qs=[c async for c in runs.iterate(agent_id="chat",status=RunStatus.PAUSED)]
        if not qs:
            r=await chatted(a,"How is it going?"); log.append(("turn",str(r.status))); qid=r.run_id
        else: qid=qs[0].run_id; log.append(("own",))
    async def answer(kid,label):
        nonlocal qid
        async with H(runs) as h:
            a=chat(h,Model(turns=["Noted."]*9),kid)
            try: r=await a.resume(qid,"approve",reviewer=USER); log.append((label,str(r.status),r.error and r.error.code))
            except Exception as e: log.append((label,"RAISED",type(e).__name__,getattr(e,"code",None)))
            await asyncio.sleep(.5)
            log.append(("chat run",await st(runs,qid))); log.append(("all chat runs",[(s.status.value,s.awaiting is not None) async for s in runs.iterate(agent_id="chat")]))
            waiting=[s.run_id async for s in runs.iterate(agent_id="chat",status=RunStatus.PAUSED)]
            if waiting: qid=waiting[0]
            log.append(("task",await st(runs,task.run_id)))
            if (await st(runs,task.run_id))[0]=="PAUSED":
                r=await chatted(a,"And now?"); log.append(("next turn",str(r.status),r.interrupt and r.interrupt.question[:20]))
                if r.status is RunStatus.PAUSED: qid=r.run_id
    await answer(pubr() if after=="other" else pub,"answer1")
    if after=="other":
        await answer(pubr(),"answer2 other"); await answer(pub,"answer3 back")
        if (await st(runs,task.run_id))[0]=="PAUSED": await answer(pub,"answer4 back")
    print("\nBG",after,"busy" if busy else "idle"); [print("   ",l) for l in log]

# ---- parent crashed between its child's pause and its own; child's engine changes then
class Crash(BaseException): pass
async def test_child_paused_parent_crashed(monkeypatch):
    runs=LocalRuns()
    def fam(h,kid):
        k=arm(h.wrap(kid,id="child"),[pay])
        async def lead(input, agent: Runtime):
            r=await k.run("pay",user="ada"); return f"{r.status}:{r.answer}:{r.error and r.error.code}"
        return h.wrap(lead,id="lead")
    real=LocalRuns.pause; n=[0]
    async def pause(self,*a,**k):
        n[0]+=1
        if n[0]==2: raise Crash
        return await real(self,*a,**k)
    async with H(runs) as h:
        a=fam(h,fn([("pay",{"amount":5})])); hd=await a.start("go",user="ada"); c=await runs.claim("w",["lead"])
        with monkeypatch.context() as m:
            m.setattr(LocalRuns,"pause",pause)
            with contextlib.suppress(BaseException): await a.execute(Job(record=c.run,worker_id="w",lease_seconds=60,store=runs))
    print("\nCRASH", await st(runs,hd.id),[ (s.agent_id,str(s.status)) async for s in runs.iterate()])
    runs._leases[hd.id]=("w",datetime.now(UTC)-timedelta(seconds=1))
    async with H(runs) as h:   # another worker, same engines: the parent pauses now
        await h.worker([fam(h,fn([("pay",{"amount":5})]))]).run_once()
    rec=await runs.get(hd.id); j=await Journal.read(rec.checkpoint,runs.artifacts,tenant=rec.tenant_id)
    print("paused parent; waiting =",getattr(j,"waiting","n/a"), await st(runs,hd.id))
    async with H(runs) as h:   # child's engine changed
        a=fam(h,react(("pay",{"amount":5}),"paid by react"))
        try: r=await a.resume(hd.id,"approve",reviewer="ada"); print("resume ->",r.status)
        except Exception as e: print("resume RAISED",type(e).__name__)
        print("after answer", await st(runs,hd.id))
        await h.worker([a]).run_once()
    print("end",await st(runs,hd.id),"fx",fx,[ (s.agent_id,str(s.status)) async for s in runs.iterate()])

# ---- a run whose paused child ended elsewhere: a stale entry refuses an answer that is not the child's
async def test_stale_waiting():
    runs=LocalRuns()
    def fam(h,kid):
        k=arm(h.wrap(kid,id="child"),[pay])
        async def lead(input, agent: Runtime):
            r=await k.run("pay",user="ada"); return f"{r.status} "+str(await agent.ask("And you?"))
        return h.wrap(lead,id="lead")
    async with H(runs) as h:
        a=fam(h,fn([("pay",{"amount":5})])); p=await a.run("go",user="ada")
        [kid]=[c async for c in runs.iterate(agent_id="child")]
        await runs.cancel(kid.run_id,reason="stopped by the operator")
        r=await a.resume(p.run_id,"approve",reviewer="ada"); print("\nSTALE",r.status,r.error,r.interrupt and r.interrupt.question)
        rec=await runs.get(p.run_id); j=await Journal.read(rec.checkpoint,runs.artifacts,tenant=rec.tenant_id); print("waiting",getattr(j,"waiting","n/a"))
    async with H(runs) as h:
        a=fam(h,react("x"))
        if rec.status is RunStatus.PAUSED:
            try: r=await a.resume(p.run_id,"answer",answer="yes",reviewer="ada"); print("resume",r.status,r.answer)
            except Exception as e: print("RAISED",type(e).__name__,str(e)[:120])

# ---- child wrapped by another harness whose id another agent of the parent's harness has: NO engine changed
async def test_two_harnesses():
    runs=LocalRuns()
    async with H(runs) as h, H(runs) as h2:
        k=arm(h2.wrap(fn([("pay",{"amount":5})]),id="child"),[pay]); h.wrap(react("x"),id="child")
        async def lead(input, agent: Runtime): r=await k.run("pay",user="ada"); return f"{r.status}:{r.answer}"
        a=h.wrap(lead,id="lead"); p=await a.run("go",user="ada")
        try: r=await a.resume(p.run_id,"approve",reviewer="ada"); print("\n2H",r.status,r.answer)
        except Exception as e: print("\n2H RAISED",type(e).__name__,str(e)[:150])

# ---- own session
async def test_own_session(tmp_path):
    runs=LocalRuns()
    for order in (["function","openai"],["openai","function","openai"]):
        qs=[]; t="-".join(order)
        for i,e in enumerate(order):
            heard=[]
            async with H(runs) as h:
                q=f"question {i} {e}"
                if e=="function": a=h.wrap(fn([],heard),id="desk"); r=await a.run(q,user="ada",thread=t)
                else:
                    tg,g=await ARMS["openai_agents"](h,[look],tmp_path,[],seen=heard); a=arm(h.wrap(tg,id="desk"),g)
                    r=await a.run(q,user="ada",thread=t,framework_options={"session":SQLiteSession(t,tmp_path/"o.db")})
            s="".join(x if isinstance(x,str) else _read(x) for x in heard)
            print("\nOWN",order,i,r.status,"prompt:",s[-600:] if e!="function" else "","missing:",[x for x in qs if x not in s]); qs.append(q)

# ---- a Claude session kept by a release with no engine, continued on Kimi right after the upgrade
@pytest.mark.parametrize("after",["kimi","react","openai_agents","function"])
async def test_claude_from_base(after,tmp_path,monkeypatch):
    runs=LocalRuns(); whole=Journal.dump
    async def on(e,q,heard):
        async with H(runs) as h:
            tg,g=await ARMS[e](h,[look],tmp_path,[],seen=heard); a=arm(h.wrap(tg if e!="function" else fn([],heard),id="desk"),g)
            return await a.run(q,user="ada",thread="t")
    with monkeypatch.context() as m:
        m.setattr(Journal,"dump",lambda j:{k:v for k,v in whole(j).items() if k!="engine"})
        await on("claude_agent_sdk","the first question",[])
    for q in("second","third"):
        heard=[]; r=await on(after,q,heard); s="".join(x if isinstance(x,str) else _read(x) for x in heard)
        print("\nCLAUDE->",after,q,r.status,"sees the first turn:", "the first question" in s)

# ---- random chats across live and restarted servers of all engines
@pytest.mark.parametrize("seed",range(12))
async def test_random_chat(seed,tmp_path):
    rnd=random.Random(seed); runs=LocalRuns(); live={}; qs=[]; bad=[]
    E=["function","react","openai_agents","claude_agent_sdk","kimi","deepagents","openai-sandbox"]
    order=[]
    async with contextlib.AsyncExitStack() as stack:
        for i in range(8):
            e=rnd.choice(E); keep=rnd.random()<.5; how=rnd.choice(["ok","ok","approve","reject","cancel"]); order.append((e,how))
            heard=[]; plan=[] if how=="ok" else [("pay",{"amount":i})]
            h=await stack.enter_async_context(H(runs)) if keep else H(runs)
            if not keep: await h.__aenter__()
            tg,g=(fn(plan,heard),[pay,look]) if e=="function" else await ARMS[e](h,[pay,look],tmp_path,plan,seen=heard)
            a=arm(h.wrap(tg,id="desk",framework_options=options_of(tg)),g); q=f"question-{i}-"
            r=await a.run(q,user="ada",thread="t")
            s="".join(x if isinstance(x,str) else _read(x) for x in heard)
            miss=[x for x in qs if x not in s]
            if miss: bad.append((i,e,miss))
            if how!="ok":
                if r.status is not RunStatus.PAUSED: bad.append((i,e,how,str(r.status),r.error))
                else:
                    r=await a.resume(r.run_id,how,reviewer="ada")
                    if (how!="cancel" and r.status is not RunStatus.SUCCESS): bad.append((i,e,how,str(r.status),r.error))
            qs.append(q)
            if not keep: await h.__aexit__(None,None,None)
    print("\nCHAT",seed,order,"BAD" if bad else "ok",bad)
    assert not bad
