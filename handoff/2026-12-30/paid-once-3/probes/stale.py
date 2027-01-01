"""A's start is being saved (its heartbeat is on its way) as B's question pauses the run; that heartbeat lands in the next
attempt, held by the same worker, just after B paid and was saved; then that worker dies. Is B paid again?"""
import asyncio, sys, logging
from datetime import UTC, datetime, timedelta
from trellis import Harness, Runtime, Settings, tool, current
from trellis.harness.runs import LocalRuns
from trellis.runs import Job
from tests.support.arm import arm
logging.disable(logging.CRITICAL)
class Killed(BaseException): pass
async def main():
    st = dict(a=None, armed=False, die=False); reached, go, landed = (asyncio.Event() for _ in range(3)); paid = []; asked = []
    class Runs(LocalRuns):
        async def start(self, s, **k):
            f = await super().start(s, **k)
            if st["armed"] and s.agent_id == f"kid{1-st['a']}": await reached.wait()
            return f
        async def heartbeat(self, *a, **k):
            c = current()
            if st["armed"] and not reached.is_set() and c and c.agent_id == f"kid{st['a']}" and c.replay.journal.started:
                reached.set()
                try: await asyncio.wait_for(go.wait(), .5)
                except TimeoutError: pass
                try: return await super().heartbeat(*a, **k)
                finally: landed.set()
            return await super().heartbeat(*a, **k)
    @tool(side_effects="irreversible")
    async def pay(amount: int) -> str:
        """Pay (amount: units)."""
        paid.append("A" if amount == st["a"] else "B"); return f"paid {amount}"
    runs = Runs()
    async with Harness(config=Settings(), runs=runs) as h:
        def pays(n):
            async def kid(input: str, agent: Runtime) -> str:
                r = str(await agent.tools.call("pay", amount=n))
                if st["die"] and n == 1 - st["a"]:
                    st["die"] = False; go.set(); await asyncio.wait_for(landed.wait(), 5); await asyncio.sleep(0); raise Killed
                return r
            return kid
        kids = [arm(h.wrap(pays(n), id=f"kid{n}"), [pay]) for n in range(2)]
        async def lead(input: str, agent: Runtime) -> str:
            return str([r.answer for r in await asyncio.gather(*(k.run("go", user="u") for k in kids))])
        l = h.wrap(lead, id="lead"); rid = (await l.start("go", user="u")).id
        async def attempt():
            c = await runs.claim("w", ["lead"])
            try: await asyncio.wait_for(l.execute(Job(record=c.run, worker_id="w", lease_seconds=60, store=runs)), 5)
            except BaseException as e:
                print("  attempt:", type(e).__name__)
                runs._leases[rid] = ("w", datetime.now(UTC) - timedelta(seconds=1))
            for _ in range(200): await asyncio.sleep(0)
            return await runs.get(rid)
        r = await attempt(); n = 0
        while r.status.value in ("PAUSED", "RUNNING") and n < 9:
            n += 1
            if r.awaiting:
                x = r.awaiting.tool_call.args["amount"]; st["a"] = x if st["a"] is None else st["a"]
                asked.append("A" if x == st["a"] else "B"); await l.resume(rid, "approve", reviewer="u")
                if len(asked) == 1: st["armed"] = True
                if len(asked) == 2: st["die"] = True
            r = await attempt()
        print(r.status.value, "asked", asked, "paid", paid, r.output)
asyncio.run(asyncio.wait_for(main(), 20))
