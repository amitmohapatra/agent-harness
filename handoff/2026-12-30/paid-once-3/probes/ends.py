"""A is cut by the pause (TaskGroup) and left; then what happens to the PARENT: cancelled while paused | its question's deadline passes | nothing;
what A's record says, and whether a later run on the same thread works."""
import asyncio, sys, logging
from datetime import UTC, datetime, timedelta
from trellis import Harness, Runtime, Settings, tool
from trellis.harness import holding
from trellis.harness.runs import LocalRuns
from tests.support.arm import arm
logging.disable(logging.CRITICAL); holding.HOLD_SECONDS = 1
async def main(how):
    began = asyncio.Event(); runs = LocalRuns()
    async with Harness(config=Settings(), runs=runs) as h:
        async def a(input: str, agent: Runtime) -> str:
            x = await agent.ask("A?"); began.set(); await asyncio.sleep(30); return x
        async def b(input: str, agent: Runtime) -> str:
            if not began.is_set() and st["n"]: await began.wait()
            return await agent.ask("B?", **({"deadline": datetime.now(UTC) + timedelta(seconds=.3)} if how == "deadline" and st["n"] else {}))
        st = {"n": 0}; ka, kb = h.wrap(a, id="a"), h.wrap(b, id="b")
        async def lead(input: str, agent: Runtime) -> str:
            if input == "later": return "later ok"
            if not st["n"]: return str((await ka.run("go", user="u")).answer)
            async with asyncio.TaskGroup() as g: ts = [g.create_task(k.run("go", user="u")) for k in (ka, kb)]
            return "done"
        l = h.wrap(lead, id="lead"); r = await l.run("go", user="u", thread="t"); st["n"] = 1
        r = await l.resume(r.run_id, "answer", answer="yes", reviewer="u")
        kid = lambda: {c.agent_id: (c.status.value, c.error and c.error.code) for c in runs._runs.values() if c.agent_id != "lead"}
        at = kid()
        if how == "cancel": await l.cancel(r.run_id, reason="no")
        await asyncio.sleep(1.5); await runs.claim("s", ["x"])
        later = await asyncio.wait_for(l.run("later", user="u", thread="t2"), 5)
        rec = await runs.get(r.run_id)
        print(f"{how:9} parent {rec.status.value} | at the pause {at} | after 1.5s (hold 1s) {kid()} | later run: {later.status.value}")
for how in ("nothing", "cancel", "deadline"):
    try: asyncio.run(asyncio.wait_for(main(how), 20))
    except BaseException as x: print(how, "ERR", type(x).__name__, str(x)[:200])
