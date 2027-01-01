import asyncio, sys, logging, time, collections
from tests.support.arm import arm
import paid2 as T
from trellis import Harness, Runtime, Settings, tool
from trellis.contracts import RunStatus
from trellis.harness.runs import LocalRuns
from trellis.harness.journal import Journal
logging.disable(logging.CRITICAL)
PAID=[]
@tool(side_effects="irreversible")
async def pay(amount:int)->str:
    """Pay (amount: units)."""
    PAID.append(amount); return f"paid {amount}"
async def drive(l,r,ans="yes",cap=10):
    asked=[]
    while r.interrupt and len(asked)<cap:
        i=r.interrupt; asked.append(i.question if not i.tool_call else f"pay {i.tool_call.args}")
        r=await l.resume(r.run_id,"approve" if i.tool_call else "answer",**({} if i.tool_call else {"answer":ans}),reviewer="u")
    return r,asked
async def depends():
    "answered A's work waits for what sibling B makes after ITS answer (deadlock?)"
    async with Harness(config=Settings(),runs=LocalRuns()) as h:
        done=asyncio.Event()
        async def a(input:str,agent:Runtime)->str: await agent.ask("A?"); await done.wait(); return "a"
        async def b(input:str,agent:Runtime)->str: await asyncio.sleep(.02); await agent.ask("B?"); done.set(); return "b"
        l=T.gathering(h,[h.wrap(a,id="a"),h.wrap(b,id="b")])
        r=await l.run("go",user="u"); 
        try: r,asked=await asyncio.wait_for(drive(l,r),4); print("  ",r.status.value,r.answer,asked)
        except TimeoutError: print("   HANG (4 s)")
async def own_question_closure():
    "the answered child's code asks through the PARENT's runtime (closure): waits for itself?"
    async with Harness(config=Settings(),runs=LocalRuns()) as h:
        box={}
        async def a(input:str,agent:Runtime)->str:
            x=await agent.ask("A?"); return x+str(await box["p"].ask("through parent?"))
        ka=h.wrap(a,id="a")
        async def lead(input:str,agent:Runtime)->str: box["p"]=agent; return str((await ka.run("go",user="u")).answer)
        l=h.wrap(lead,id="lead"); r=await l.run("go",user="u")
        try: r,asked=await asyncio.wait_for(drive(l,r),4); print("  ",r.status.value,r.answer,asked)
        except TimeoutError: print("   HANG (4 s)")
async def own_tool_closure():
    "the answered child calls the PARENT's tool needing approval (agent.tools of the parent by closure)"
    async with Harness(config=Settings(),runs=LocalRuns()) as h:
        box={}; PAID.clear()
        async def a(input:str,agent:Runtime)->str:
            x=await agent.ask("A?"); return x+str(await box["p"].tools.call("pay",amount=3))
        ka=h.wrap(a,id="a")
        async def lead(input:str,agent:Runtime)->str: box["p"]=agent; return str((await ka.run("go",user="u")).answer)
        l=arm(h.wrap(lead,id="lead"),[pay]); r=await l.run("go",user="u")
        try: r,asked=await asyncio.wait_for(drive(l,r),4); print("  ",r.status.value,r.answer,asked,PAID)
        except TimeoutError: print("   HANG (4 s)")
class Gone(LocalRuns): pass
async def gone():
    "child answered, worker died before a save, then the child's own journal is gone"
    from trellis.runs.errors import NotFoundError
    async with Harness(config=Settings(),runs=T.Dying()) as h:
        PAID.clear(); runs=h.runs
        async def k(input:str,agent:Runtime)->str: a=await agent.tools.call("pay",amount=1); return f"{a} {await agent.ask('Sure?')}"
        l=T.calling_one(h,arm(h.wrap(k,id="kid"),[pay])); rid=(await l.start("go",user="ada")).id
        await T._question(h,l,rid); await l.resume(rid,"approve",reviewer="u"); await T._question(h,l,rid); await l.resume(rid,"answer",answer="yes",reviewer="u")
        runs.armed=True; await T._dies(runs,l,rid); runs.armed=False
        kid=next(r for r in runs._runs.values() if r.agent_id=="kid"); real=runs.artifacts.get_payloads
        from trellis.runs.payloads import SEGMENTS, PayloadRef
        mine=[PayloadRef.model_validate(x) for x in kid.checkpoint[SEGMENTS]]
        kind=sys.argv[2] if len(sys.argv)>2 else "gone"
        async def bad(segs,*,tenant):
            if any(s in mine for s in segs): raise (NotFoundError("gone",code="NOT_FOUND",status=404) if kind=="gone" else OSError("blip"))
            return await real(segs,tenant=tenant)
        runs.artifacts.get_payloads=bad
        for _ in range(4):
            if not await h.worker([l]).run_once(): break
            f=await runs.get(rid); print("  ",f.status.value,f.awaiting and f.awaiting.question,f.error and f.error.message,f.output,PAID)
            if f.status is RunStatus.PAUSED: tc=f.awaiting.tool_call; await l.resume(rid,"approve" if tc else "answer",**({} if tc else {"answer":"yes"}),reviewer="u")
        print("   kid",[(r.agent_id,r.status.value) for r in runs._runs.values()])
async def cancelled_then_recalled():
    "answered child cut by the caller's own limit; its journal stays; parent asks, calls again the same kid id"
    async with Harness(config=Settings(),runs=LocalRuns()) as h:
        PAID.clear()
        async def k(input:str,agent:Runtime)->str: a=await agent.tools.call("pay",amount=1); await asyncio.sleep(.3); return a
        kid=arm(h.wrap(k,id="kid"),[pay])
        async def lead(input:str,agent:Runtime)->str:
            try: return str((await asyncio.wait_for(kid.run("go",user="u"),.1)))[:60]
            except TimeoutError: return "timeout then "+str(await agent.ask("go on?"))
        l=h.wrap(lead,id="lead"); r,asked=await drive(l,await l.run("go",user="u")); print("  ",r.status.value,r.answer,asked,PAID)
async def main():
    for n in sys.argv[1].split(","):
        print(n,globals()[n].__doc__ or ""); 
        try: await asyncio.wait_for(globals()[n](),20)
        except BaseException as e: print("   raised",repr(e)[:200])
asyncio.run(main())
