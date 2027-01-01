"""Two sub-agents at once, working in step (a barrier after each one's approval: neither pays until both are approved)."""
import asyncio, sys, logging
import paid2 as T
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings
from trellis.harness.runs import LocalRuns
logging.disable(logging.CRITICAL)
async def main():
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        ok = {"a": asyncio.Event(), "b": asyncio.Event()}
        def k(me, other):
            async def kid(input: str, agent: Runtime) -> str:
                await agent.ask(f"{me} may go?"); ok[me].set(); await ok[other].wait(); return f"{me} done"
            return h.wrap(kid, id=me)
        l = T.gathering(h, [k("a", "b"), k("b", "a")]); asked = []
        r = await l.run("go", user="u", run_timeout=float(sys.argv[1]) if len(sys.argv) > 1 else None)
        while r.interrupt and len(asked) < 6: asked.append(r.interrupt.question); r = await l.resume(r.run_id, "answer", answer="y", reviewer="u")
        print(r.status.value, r.answer, r.error and r.error.message, asked)
try: asyncio.run(asyncio.wait_for(main(), 8))
except TimeoutError: print("HANG: 8 s, no end")
