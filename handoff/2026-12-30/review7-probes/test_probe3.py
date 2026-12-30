from test_probe import *
from test_probe import _r, _read
done=[]
@tool(side_effects="irreversible")
def free(amount: int) -> str:
    """x"""
    return "x"
def slow_tools(gate):
    @tool(side_effects="read")
    async def step(n: int) -> str:
        """A step that waits."""
        done.append(n)
        if n==2: await gate.wait()
        return f"s{n}"
    return [pay,step]
@pytest.mark.parametrize("changed",["none","running-child"])
async def test_running_sibling(changed):
    """Child A asks while child B is under way; the parent pauses; the server restarts; B's engine changed."""
    runs=LocalRuns(); done.clear()
    def fam(h,gate,b):
        ka=arm(h.wrap(fn([("pay",{"amount":5})]),id="a"),[pay]); kb=arm(h.wrap(b,id="b"),slow_tools(gate))
        async def lead(input, agent: Runtime):
            x,y=await asyncio.gather(ka.run("a",user="ada"),kb.run("b",user="ada")); return f"{x.status}:{x.answer}|{y.status}:{y.answer}:{y.error and y.error.code}"
        return h.wrap(lead,id="lead")
    plan=[("step",{"n":1}),("step",{"n":2}),("step",{"n":3})]
    g=asyncio.Event()
    async with H(runs) as h:
        a=fam(h,g,fn(plan)); t=asyncio.create_task(a.run("go",user="ada")); 
        d,_=await asyncio.wait([t],timeout=2); print("\nSIB",changed,"paused while B works:",bool(d))
        if not d: g.set()
        p=await t; print("  first",p.status,[(s.agent_id,s.status.value) async for s in runs.iterate()],done)
        rec=await runs.get(p.run_id); j=await Journal.read(rec.checkpoint,runs.artifacts,tenant=rec.tenant_id); print("  waiting",getattr(j,"waiting","n/a"),"children",list(j.children))
    print("  after close",[(s.agent_id,s.status.value) async for s in runs.iterate()])
    g2=asyncio.Event(); g2.set()
    async with H(runs) as h:
        a=fam(h,g2,fn(plan) if changed=="none" else react(("step",{"n":1}),"b by react"))
        try: r=await a.resume(p.run_id,"approve",reviewer="ada"); print("  resumed",r.status,r.answer,r.error)
        except Exception as e: print("  RAISED",type(e).__name__,str(e)[:100])
    print("  end",[(s.agent_id,s.status.value) async for s in runs.iterate()],"steps",done,"paid",fx)

# the refused cancel / child paths
@pytest.mark.parametrize("engine",["function","react","openai_agents","claude_agent_sdk","kimi"])
async def test_refused_crash_then_back(engine,tmp_path):
    """Own-session OpenAI: refused, then changed back on the same server."""
async def test_own_session_refused_then_back(tmp_path):
    for via in("wrap","run"):
        runs=LocalRuns(); o={"session":SQLiteSession("x"+via,tmp_path/"x.db")}
        async def mk(h,e):
            if e=="function": return arm(h.wrap(fn([]),id="desk"),[pay])
            tg,g=await ARMS["openai_agents"](h,[pay],tmp_path,[("pay",{"amount":5})],seen=[]); return arm(h.wrap(tg,id="desk",framework_options=o if via=="wrap" else {}),g)
        async with H(runs) as h:
            try: p=await (await mk(h,"o")).run("pay",user="ada",thread="t",**({"framework_options":o} if via=="run" else {}))
            except Exception as e: print("\nOWNREF",via,"cannot:",str(e)[:150]); continue
        async with H(runs) as h:
            try: await (await mk(h,"function")).resume(p.run_id,"approve",reviewer="ada")
            except Exception as e: print("\nOWNREF",via,type(e).__name__)
        async with H(runs) as h:
            try: r=await (await mk(h,"o")).resume(p.run_id,"approve",reviewer="ada"); print("  back",r.status,r.answer,r.error,fx)
            except Exception as e: print("  back RAISED",type(e).__name__,str(e)[:200],await st(runs,p.run_id))
