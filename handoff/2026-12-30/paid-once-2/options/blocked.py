"""The run's async code blocks its own loop on a thread that calls a sub-agent ("async from sync" helper)."""
import asyncio, os, sys, logging
from concurrent.futures import ThreadPoolExecutor
from trellis import Harness, Runtime, Settings
from trellis.harness.runs import LocalRuns
logging.disable(logging.CRITICAL)
async def main():
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        async def a(input, agent: Runtime) -> str: return "done"
        ka=h.wrap(a,id="a")
        async def lead(input, agent: Runtime) -> str:
            import contextvars; c=contextvars.copy_context()
            f=ThreadPoolExecutor().submit(lambda: c.run(lambda: asyncio.run(ka.run("go",user="u"))))
            try: return str(f.result(timeout=4).answer)
            except TimeoutError: print("DEADLOCK"); sys.stdout.flush(); os._exit(1)
        r=await h.wrap(lead,id="lead").run("go",user="u"); print("END",r.status.value,r.answer)
asyncio.run(main())
