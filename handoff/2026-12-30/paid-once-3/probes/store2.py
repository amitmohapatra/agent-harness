"""The store refuses once, k-th time, a child's answer (before it is taken, or after): under a worker or in process; retryable or not; 1 or 3 children; gather or group. What the lead says, what is paid, what is left."""
import asyncio, logging, collections, sys, contextlib
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, tool
from trellis.harness.runs import LocalRuns
logging.disable(logging.CRITICAL)
PAID=[]
def said(r): return str(r.answer if r.error is None else r.error.message)
from httpx import ConnectError
class R(LocalRuns):
    k=0; n=0; what=""; err=OSError
    def _r(self,w):
        if w==self.what:
            self.n+=1
            if self.n==self.k: raise self.err("store down "+w)
    async def resume(self,res,**k):
        kid=self._runs[res.run_id].parent_run_id
        if kid: self._r("resume")
        out=await super().resume(res,**k)
        if kid: self._r("resumed")
        return out
@tool(side_effects="irreversible")
async def pay(amount:int)->str:
    """Pay (amount: units)."""
    await asyncio.sleep(.003*amount); PAID.append(amount); await asyncio.sleep(.003); return f"paid {amount}"
async def one(mode,what,k,n,err,group):
    PAID.clear(); runs=R(); runs.what=what; runs.k=k; runs.err=err
    async with Harness(config=Settings(),runs=runs) as h:
        def mk(i):
            async def kid(input,agent): return str(await agent.tools.call("pay",amount=i))
            return arm(h.wrap(kid,id=f"kid{i}"),[pay])
        ks=[mk(i) for i in range(n)]
        async def lead(input,agent):
            if group:
                async with asyncio.TaskGroup() as g: ts=[g.create_task(x.run("go",user="u")) for x in ks]
                return " ".join(said(t.result()) for t in ts)
            return " ".join(said(x) for x in await asyncio.gather(*(x.run("go",user="u") for x in ks)))
        l=h.wrap(lead,id="lead"); wk=h.worker([l]); log=[]; asked=collections.Counter(); rid=None
        if mode=="worker": rid=(await l.start("go",user="u")).id
        r=None
        for _ in range(40):
            if mode=="worker": await wk.run_once()
            else:
                res=await (l.run("go",user="u") if rid is None else l.resume(rid,"approve",reviewer="u")); rid=res.run_id
            r=await runs.get(rid); log.append(r.status.value)
            if r.status.value=="PAUSED":
                asked[r.awaiting.tool_call.args["amount"]]+=1
                if mode=="worker": await l.resume(rid,"approve",reviewer="u")
            elif r.final: break
            else: await asyncio.sleep(.1)
        await asyncio.sleep(.1)
        fl=(" TWICE" if len(set(PAID))<len(PAID) else "")+(" ASKEDAGAIN" if any(v>1 for v in asked.values()) else "")+(" OPEN" if any(not x.final for x in runs._runs.values()) else "")
        if r.status.value=="SUCCESS" and any(i not in PAID for i in range(n)) and "may or may not" not in str(r.output): fl+=" SILENT-UNPAID"
        unp=[i for i in asked if i not in PAID]
        msg=r.error.message if r.error else ""
        if r.status.value=="ERROR": fl+="".join(f" UNNAMED{i}" for i in unp if f"kid{i}" not in msg)+"".join(f" FALSELY{i}" for i in PAID if f"kid{i}" in msg.split("; approved, and")[0])
        print(mode,"group " if group else "gather",what,k,"n",n,err.__name__,collections.Counter(log).most_common(),"paid",PAID,fl,"|",(msg or str(r.output))[:330],[(x.agent_id,x.status.value) for x in runs._runs.values()],flush=True)
async def main():
    for mode in ("inproc","worker"):
        for err in (OSError,ConnectError):
            for group in (False,True):
                for n in (1,3):
                    for what in ("resume","resumed"):
                        for k in range(1,n+1):
                            try: await asyncio.wait_for(one(mode,what,k,n,err,group),20)
                            except BaseException as e: print(mode,group,what,k,n,err.__name__,"RAISED",type(e).__name__,str(e)[:100],"paid",PAID)
asyncio.run(main())
