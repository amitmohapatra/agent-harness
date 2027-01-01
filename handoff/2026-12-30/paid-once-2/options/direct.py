"""The run's own task is under the limit itself, A beside it in a task. argv: tool|timeout"""
import asyncio, sys, logging
from trellis import Harness, Runtime, Settings, tool, current
from trellis.harness.runs import LocalRuns
from tests.support.arm import arm
logging.disable(logging.CRITICAL)
@tool(side_effects="read", call_timeout=.2)
async def transfer(amount: int) -> str:
    """Transfer once the person gave the account (amount: units)."""
    return f"sent {amount} to {await current().ask('Which account?')}"
async def main():
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        async def a(input, agent: Runtime) -> str:
            x=await agent.ask("A?"); await asyncio.sleep(.5); return x
        ka=h.wrap(a,id="a")
        async def lead(input, agent: Runtime) -> str:
            t=asyncio.create_task(ka.run("go",user="u"))
            if agent.attempt==1: return str((await t).answer)
            await asyncio.sleep(.02)
            try:
                if sys.argv[1]=="tool": x=await agent.tools.call("transfer",amount=5)
                else:
                    async with asyncio.timeout(.2): x=await agent.ask("Which account?")
            except TimeoutError: x="timed out, question lost"
            except Exception as e: x=f"ERR {e}"
            return f"{(await t).answer} | {x}"
        l=arm(h.wrap(lead,id="lead"),[transfer]); asked=[]
        r=await l.run("go",user="u")
        while r.interrupt and len(asked)<8:
            asked.append(r.interrupt.question); r=await l.resume(r.run_id,"answer",answer="yes",reviewer="u")
        print("END",r.status.value,r.answer,"asked",asked)
asyncio.run(asyncio.wait_for(main(),20))
