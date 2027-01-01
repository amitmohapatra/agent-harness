"""Shared primitives across loops: two kids in sync nodes (threads). argv: gate|spent|same N"""
import asyncio, sys, os, collections, logging, time
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, tool, current
from trellis.harness import admission, budget
from trellis.harness.runs import LocalRuns
logging.disable(logging.CRITICAL)
MODE=sys.argv[1]
@tool(side_effects="read")
async def look(x:int)->str:
    """Look (x: which)."""
    await asyncio.sleep(.05); return "f"
class Slow(LocalRuns):
    async def heartbeat(self,*a,**k):
        await asyncio.sleep(.03); return await super().heartbeat(*a,**k)
async def one():
    admission.ADMISSION=admission.Admission(start=1,ceiling=1) if MODE=="gate" else admission.Admission()
    async with Harness(config=Settings(),runs=Slow() if MODE=="spent" else LocalRuns()) as h:
        async def kid(input,agent:Runtime)->str:
            for i in range(5):
                if MODE=="spent": budget.account(agent,model="m",input_tokens=5,output_tokens=2); await agent.spent_saved()
                else: await asyncio.sleep(.02)
            return "k"
        def node(k):
            def n(state): return {"messages":[AIMessage(str(asyncio.run(k.run("go",user="u")).answer))]}
            return n
        def same(state):
            r=asyncio.run(current().tools.call("look",x=1)); return {"messages":[AIMessage(str(r))]}
        g=StateGraph(MessagesState)
        for i in range(3): g.add_node(f"n{i}",same if MODE=="same" else node(h.wrap(kid,id=f"kid{i}"))); g.add_edge(START,f"n{i}")
        lead=h.wrap(g.compile(),id="lead")
        if MODE=="same": arm(lead,[look])
        rid=(await lead.start("go",user="u")).id
        t=asyncio.create_task(h.worker([lead]).run_once()); d,_=await asyncio.wait({t},timeout=4)
        r=await h.runs.get(rid)
        return "HANG" if not d else f"{r.status.value} {r.error and r.error.message[-110:]}"
async def main():
    c=collections.Counter()
    for _ in range(int(sys.argv[2])): c[await one()]+=1
    print(MODE,dict(c)); sys.stdout.flush(); os._exit(0)
asyncio.run(main())
