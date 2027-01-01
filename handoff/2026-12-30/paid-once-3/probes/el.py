"""Sub-agent A (answered, works 3 s) beside an MCP server's question in the middle of a call (elicitation); call_timeout=2 here, 120 s by default."""
import asyncio, sys, logging
from pathlib import Path
import tests.support.arm as s
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, mcp, stdio
from trellis.harness.runs import LocalRuns
SERVER=Path(s.__file__).parent/"mcp_asking_server.py"
from trellis.harness.governance import decision as _d
_d.ACTIONS["write"]=_d.ACTIONS["irreversible"]=_d.Action.ANNOUNCE  # as approved for the conversation
async def main():
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        async def a(input: str, agent: Runtime) -> str:
            x=await agent.ask("A?"); await asyncio.sleep(8); return x
        ka=h.wrap(a,id="a")
        async def lead(input: str, agent: Runtime) -> str:
            async def t():
                if agent.attempt==1: await asyncio.sleep(1)
                try: return await agent.tools.call("shop-order",item="shirt")
                except Exception as e: return f"TOOL ERROR {type(e).__name__}: {e}"
            r,x=await asyncio.gather(ka.run("go",user="u"),t()); return f"{r.answer} | {x}"
        l=arm(h.wrap(lead,id="lead"),[mcp(stdio(sys.executable,str(SERVER)))]); asked=[]
        r=await l.run("go",user="u")
        while r.interrupt and len(asked)<8:
            i=r.interrupt; asked.append(i.question[:40])
            r=await l.resume(r.run_id,"approve" if i.tool_call else "answer",**({} if i.tool_call else {"answer":"L" if "size" in i.question else "yes"}),reviewer="u")
        print("END",r.status.value,r.answer,r.error and r.error.message,"asked",asked)
asyncio.run(asyncio.wait_for(main(),400))
