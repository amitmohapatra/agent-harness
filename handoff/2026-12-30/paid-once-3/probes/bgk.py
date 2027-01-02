"""ReAct-free check: a store that refuses the PARENT's pause while A answered; and a store that refuses A's end under gather many orders: payments/questions."""
import asyncio, sys, logging, collections
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, tool
from trellis.harness.runs import LocalRuns
logging.disable(logging.CRITICAL)
PAID=[]
class R(LocalRuns):
    k=0; n=0; what=()
    def _r(self,w):
        if w in self.what:
            self.n+=1
            if self.n==self.k: raise OSError("store down "+w)
    async def finish(self,*a,**k): self._r("finish"); return await super().finish(*a,**k)
    async def pause(self,*a,**k): self._r("pause"); return await super().pause(*a,**k)
    async def resume(self,res,**k):
        kid=self._runs[res.run_id].parent_run_id
        if kid: self._r("resume")
        out=await super().resume(res,**k)
        if kid: self._r("resumed")
        return out
@tool(side_effects="irreversible")
async def pay(amount:int)->str:
    """Pay (amount: units)."""
    await asyncio.sleep(.003*amount); PAID.append(amount); return f"paid {amount}"
async def one(what,k,tol):
    PAID.clear(); runs=R(); runs.what=what; runs.k=k
    async with Harness(config=Settings(),runs=runs) as h:
        def mk(i):
            async def kid(input:str,agent:Runtime)->str: a=await agent.tools.call("pay",amount=i); return f"{a} {await agent.ask(f'sure {i}?')}"
            return arm(h.wrap(kid,id=f"kid{i}"),[pay])
        ks=[mk(i) for i in range(3)]
        async def lead(input:str,agent:Runtime)->str:
            async def c(k):
                try: return str((await k.run("go",user="u")).answer)
                except OSError as e: return f"[{e}]"
            d=await asyncio.gather(*(c(k) if tol else k.run("go",user="u") for k in ks)); return " ".join(x if tol else str(x.answer) for x in d)
        l=h.wrap(lead,id="lead"); asked=collections.Counter(); end=None
        try:
            r=await l.run("go",user="u")
            while r.interrupt and sum(asked.values())<15:
                i=r.interrupt; asked[i.question if not i.tool_call else f"pay {i.tool_call.args['amount']}"]+=1
                r=await l.resume(r.run_id,"approve" if i.tool_call else "answer",**({} if i.tool_call else {"answer":"yes"}),reviewer="u")
            end=r.status.value
        except OSError as e: end=f"raised {e}"
        await asyncio.sleep(.02)
        return end,dict(asked),list(PAID),runs.n>=k,[(x.agent_id,x.status.value,x.error and x.error.code) for x in runs._runs.values()]
async def main():
    for what in ("resume","resumed"):
        for k in range(1,10):
            try: end,asked,paid,fired,st=await asyncio.wait_for(one((what,),k,False),8)
            except TimeoutError: print(what,k,"HANG"); continue
            if not fired: break
            print(what,k,end,"asked",asked,"paid",paid,"TWICE" if len(set(paid))<len(paid) else "",st,flush=True)
asyncio.run(main())
