import asyncio, logging, tests.integration.test_engine_change_families as F
from trellis.harness.runs import LocalRuns
from trellis.harness import pipeline
logging.disable(logging.CRITICAL)
log=[]
async def main():
    runs=LocalRuns()
    p=LocalRuns.pause
    async def pause(self,i,**k): log.append("pause written: "+self._runs[i.run_id].agent_id); return await p(self,i,**k)
    LocalRuns.pause=pause
    o=pipeline._paused
    async def pp(agent,*a): log.append("pause begins: "+agent.id); return await o(agent,*a)
    pipeline._paused=pp
    class L(list):
        def append(self,x): log.append(f"PAID {x}"); super().append(x)
    F.paid=L()
    async with F.beside(runs, other=F.pays(6)) as lead:
        first=await lead.run("go",user="ada")
        while sum(r.status.value=="PAUSED" for r in runs._runs.values())<3: await asyncio.sleep(0)
        log.append("--- approve"); await lead.resume(first.run_id,"approve",reviewer="ada"); log.append("--- asked the second")
        await asyncio.sleep(.1)
    print("\n".join(log))
asyncio.run(main())
