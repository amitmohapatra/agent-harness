import json, os
import fam
from fam import *
from fam import _reset, _paused, _busy
from datetime import datetime, UTC, timedelta
from tests.integration.test_results_across_turns import stock_list
def show(*a): print("P:",*a)
def lapse(runs, run_id): runs._leases[run_id]=("dying", datetime.now(UTC)-timedelta(seconds=1))
async def dying(runs, agent, mp, after, ids=("lead",)):
    pause,count=LocalRuns.pause,iter(range(100))
    async def dies(self,*a,**k):
        if next(count)==after: raise Crash
        return await pause(self,*a,**k)
    c=await runs.claim("dying",list(ids))
    with mp.context() as m:
        m.setattr(LocalRuns,"pause",dies)
        with contextlib.suppress(BaseException):
            await agent.execute(Job(record=c.run,worker_id="dying",lease_seconds=60,store=runs))
    lapse(runs,c.run.run_id)
@contextlib.contextmanager
def older(mp):
    whole=Journal.dump
    with mp.context() as m:
        m.setattr(Journal,"dump",lambda j:{k:v for k,v in whole(j).items() if k not in("engine","engines")})
        if hasattr(background,"ENGINES"):
            st=background._started
            async def s(rt,a,i,**k):
                r=await st(rt,a,i,**k); r.metadata["trellis_background"].pop("engines",None); return r
            m.setattr(background,"_started",s)
        yield

async def old_prefix(runs,monkeypatch):
    out=[]
    @contextlib.asynccontextmanager
    async def fam_():
        async with Harness(config=Settings(),runs=runs) as h:
            async def k(input,agent):
                r=str(await agent.tools.call("stock_list"))
                if input=="3": await agent.tools.call("pay",amount=5)
                return f"{input}:{len(r)}"
            async def _k(input: str, agent: Runtime) -> str: return await k(input,agent)
            kid=arm(h.wrap(_k,id="kid"),[stock_list,pay])
            async def lead(input: str, agent: Runtime) -> str:
                rs=[(await kid.run(str(n),user="ada")).answer for n in range(1,5)]
                j=agent.replay.journal
                out.append((sorted(j.prefixes.values()),sorted(j.named.values())))
                q=[]
                for p,n in j.named.items():
                    try: q.append((n,str(await agent.tools.call("query_result",file_path=p,sql=f"SELECT count(*) AS c FROM {n}"))[:120]))
                    except Exception as e: q.append((n,type(e).__name__,str(e)[:300]))
                out.append(q)
                return " ".join(map(str,rs))
            yield arm(h.wrap(lead,id="lead"),[stock_list])
    async with fam_() as lead:
        run_id=(await lead.start("go",user="ada")).id
        await dying(runs,lead,monkeypatch,1)
        await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id,"approve",reviewer="ada")
        await lead.harness.worker([lead]).run_once()
    r=await record_of(runs,run_id); show("prefix",r.status,r.output,r.error,paid)
    for o in out: show(o)

async def test_late_leak(runs,monkeypatch):
    """no engine changed; a sub-agent wrapped inside the task's code"""
    monkeypatch.setattr(background,"idle",_busy)
    async with Harness(config=Settings(),runs=runs) as h:
        async def task(input: str, agent: Runtime) -> str:
            """Publish a report."""
            await gate[-1].wait()
            kid=arm(h.agents.get("late") or h.wrap(publisher(),id="late"),[publish])
            return f"DONE: {(await kid.run(input,user=USER)).answer}"
        t=h.wrap(task,id="publisher")
        a=h.wrap(ReAct("You help.",Model(turns=[PUBLISH,"Started.",*["Noted."]*6]),subagents=[t]),id="chat")
        await started(runs,a)
        rec=await task_of(runs); show("late: task awaiting.payload keys",sorted((rec.awaiting.payload or {})), (rec.awaiting.payload or {}).get("trellis_engines"))
        show("inbox",[(s.agent_id,sorted(s.awaiting.payload or {})) for s in await h.inbox()])
        await chatted(a,"how?"); turn=await asking(runs)
        show("chat payload",sorted((await record_of(runs,turn)).awaiting.payload or {}))

async def test_main_task(runs,monkeypatch):
    monkeypatch.setattr(background,"idle",_busy)
    @contextlib.asynccontextmanager
    async def server(turns,printer):
        async with Harness(config=Settings(),runs=runs) as h:
            kid=arm(h.wrap(printer,id="printer"),[publish])
            async def twice(input: str, agent: Runtime) -> str:
                """Publish a report."""
                await gate[-1].wait()
                first=await agent.tools.call(publish,topic="draft")
                return f"{first}, {(await kid.run(input,user=USER)).answer}"
            task=arm(h.wrap(twice,id="publisher"),[publish])
            yield h.wrap(ReAct("You help.",Model(turns=turns),subagents=[task]),id="chat")
    with older(monkeypatch):
        async with server([PUBLISH,"Started."],publisher()) as a: await started(runs,a)
    async with server(["Noted."]*6,publisher()) as a:
        await chatted(a,"How?"); await a.resume(await asking(runs),"approve",reviewer=USER)
        async def printing():
            return bool([s async for s in runs.iterate(agent_id="printer",status=RunStatus.PAUSED)]) and await _paused(runs)
        await until(printing)
    async with server(["Noted."]*6,publishes()) as a:
        await chatted(a,"And now?"); turn=await asking(runs)
        try: d=await a.resume(turn,"approve",reviewer=USER); show("main_task answered",d.status,d.answer,d.error)
        except Exception as e: show("main_task refused",type(e).__name__)
        await asyncio.sleep(.5)
        show("then",await open_runs(runs),"task",(await task_of(runs)).output,(await task_of(runs)).error)

async def test_main_mid(runs,monkeypatch):
    @contextlib.asynccontextmanager
    async def server(child):
        async with Harness(config=Settings(),runs=runs) as h:
            kid=arm(h.wrap(child,id="child"),[pay])
            async def mid(input: str, agent: Runtime) -> str:
                a=await agent.ask("Go on?")
                return f"{a} {(await kid.run('go',user='ada')).answer}"
            m=h.wrap(mid,id="middle"); yield h.wrap(middle(m),id="lead")
    with older(monkeypatch):
        async with server(pays()) as l:
            run_id=(await l.start("go",user="ada")).id; await l.harness.worker([l]).run_once()
    async with server(pays()) as l:
        await l.resume(run_id,"answer",answer="yes",reviewer="ada")
        await dying(runs,l,monkeypatch,2)
        show("after crash",await open_runs(runs))
    async with server(react()) as l:
        await l.harness.worker([l]).run_once(); r=await record_of(runs,run_id); show("taken over",r.status,r.error)
        if r.status is RunStatus.PAUSED:
            try: await l.resume(run_id,"approve",reviewer="ada"); show("main_mid ANSWER TAKEN")
            except Exception as e: show("main_mid refused",type(e).__name__); return
            await l.harness.worker([l]).run_once()
        r=await record_of(runs,run_id); show("end",r.status,r.output,r.error,paid,await open_runs(runs))
