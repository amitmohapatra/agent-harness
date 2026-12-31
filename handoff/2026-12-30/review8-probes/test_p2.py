from test_p1 import *
from test_p1 import _reset, _busy, _paused
from trellis.harness.tools import query as Q
@tool(side_effects="read")
def big(n: int) -> str:
    """rows"""
    return json.dumps([{"sku":f"S{n}-{i}","v":n} for i in range(6000+n)])
import test_p1
for n in list(globals()):
    if n.startswith("test_") and callable(globals()[n]): del globals()[n]
async def test_prefix2(runs,monkeypatch):
    out=[]
    S=lambda n:("big",{"n":n})
    turns=[S(1),"one",S(2),"two",S(3),("pay",{"amount":5}),"three",S(4),"four"]
    async with Harness(config=Settings(),runs=runs) as h:
        kid=arm(h.wrap(ReAct("k",ScriptedChat(turns)),id="kid"),[big,pay])
        async def lead(input: str, agent: Runtime) -> str:
            rs=[(await kid.run(str(n),user="ada")).answer for n in range(1,5)]
            j=agent.replay.journal
            out.append((sorted(j.prefixes.values()),{**j.named},len(j.results),len(j.stored)))
            out.append(("tables",Q.tables(agent)))
            try:
                from types import SimpleNamespace
                texts=Q.saved(agent)
                for n in sorted(set(j.named.values())): out.append((n, Q.ENGINE.named(dict(texts),Q.tables(agent))[0].keys() if 0 else [p[-6:] for p,m in j.named.items() if m==n]))
            except Exception as e: out.append(repr(e))
            for p,n in []:
                try: out.append((n,str(await agent.tools.call("query_result",file_path=p,sql=f"SELECT count(*) AS c FROM {n}"))[:200]))
                except Exception as e: out.append((n,type(e).__name__,str(e)[:300]))
            return " ".join(map(str,rs))
        lead=arm(h.wrap(lead,id="lead"),[stock_list])
        run_id=(await lead.start("go",user="ada")).id
        await dying(runs,lead,monkeypatch,1)
        await lead.harness.worker([lead]).run_once()
        await lead.resume(run_id,"approve",reviewer="ada")
        await lead.harness.worker([lead]).run_once()
    r=await record_of(runs,run_id); show("prefix",r.status,r.output,r.error,paid)
    for o in out: show(o)

async def test_main_chat(runs,monkeypatch):
    """chat's turn asked on main; the task began on the branch; then its engine changes"""
    monkeypatch.setattr(background,"idle",_busy)
    async with chat(runs,[PUBLISH,"Started."]) as a: await started(runs,a)
    if hasattr(background,"kept_question"):
        with older(monkeypatch) as _:
            async with chat(runs,["Noted."]*6) as a: await chatted(a,"how?"); turn=await asking(runs)
    else:
        async with chat(runs,["Noted."]*6) as a: await chatted(a,"how?"); turn=await asking(runs)
    async with chat(runs,["Noted."]*6,changed=publishes()) as a:
        try: d=await a.resume(turn,"approve",reviewer=USER); show("main_chat answered",d.status,d.answer,d.error and d.error.code)
        except Exception as e: show("main_chat refused",type(e).__name__)
        await asyncio.sleep(.5)
        show("then",await open_runs(runs),"task",(await task_of(runs)).output)

async def test_spend(runs,monkeypatch):
    """lead's last save is its spending alone; the kid at work; the kid's engine changes"""
    from datetime import datetime
    seen=[]
    class Dies(ScriptedChat): pass
    @contextlib.asynccontextmanager
    async def server(child,lead_turns):
        async with Harness(config=Settings(),runs=runs) as h:
            kid=arm(h.wrap(child,id="child"),[pay,step])
            async def lead(input: str, agent: Runtime) -> str:
                await agent.tools.call("step",n=1)
                r=await kid.run("go",user="ada"); seen.append((r.status,r.error and r.error.code)); 
                return f"{r.status.value} {r.answer}"
            yield arm(h.wrap(lead,id="lead"),[step])
    async def died(runs,l):
        c=await runs.claim("dying",["lead"])
        beat=LocalRuns.heartbeat
        async def dead(self,*a,**k): raise Crash
        t=asyncio.ensure_future(l.execute(Job(record=c.run,worker_id="dying",lease_seconds=60,store=runs)))
        await until(lambda: _two()); await asyncio.sleep(.3)
        monkeypatch.setattr(LocalRuns,"heartbeat",dead); monkeypatch.setattr(LocalRuns,"finish",dead); monkeypatch.setattr(LocalRuns,"pause",dead)
        t.cancel()
        with contextlib.suppress(BaseException): await t
        monkeypatch.undo(); lapse(runs,c.run.run_id)
    async def _two(): return 2 in steps
    async with server(react(("step",{"n":2}),"done"),None) as l:
        run_id=(await l.start("go",user="ada")).id
        await died(runs,l)
    another_server()
    rec=await record_of(runs,run_id); j=await Journal.read(rec.checkpoint,runs.artifacts,tenant=rec.tenant_id); d=j.dump()
    show("saved",{k:d.get(k) for k in("engine","engines","prefixes")},[c.get("engine") for c in d.get("children",{}).values()],await open_runs(runs))
    async with server(works(),None) as l:
        await l.harness.worker([l]).run_once()
    r=await record_of(runs,run_id); show("spend end",r.status,r.output,r.error and r.error.code,seen,steps,await open_runs(runs))
