"""A cut by B's question with its approved payment not begun (point=before) or its start being saved; the person answers B after WAIT
seconds; a hold lasts HOLD seconds (60 for real). argv: shape before|executing WAIT worker|inproc"""
import asyncio, sys, logging
from trellis import Harness, Runtime, Settings, tool
from trellis.harness import holding
from trellis.harness.runs import LocalRuns
from tests.support.arm import arm
logging.disable(logging.CRITICAL)
holding.HOLD_SECONDS = 1
async def main(shape, point, wait, mode):
    reached, go = asyncio.Event(), asyncio.Event(); st = dict(a=None); paid = []; asked = []
    class Runs(LocalRuns):
        async def start(self, s, **k):
            f = await super().start(s, **k)
            if st["a"] is not None and s.agent_id == f"kid{1-st['a']}": await reached.wait()
            return f
    runs = Runs()
    async def at(n, p):
        if st["a"] == n and p == point and not reached.is_set(): reached.set(); await go.wait()
    @tool(side_effects="irreversible")
    async def pay(amount: int) -> str:
        """Pay (amount: units)."""
        paid.append("A" if amount == st["a"] else "B"); await at(amount, "executing"); return f"paid {amount}"
    async with Harness(config=Settings(), runs=runs) as h:
        def pays(n):
            async def kid(input: str, agent: Runtime) -> str:
                await at(n, "before"); return str(await agent.tools.call("pay", amount=n))
            return kid
        kids = [arm(h.wrap(pays(n), id=f"kid{n}"), [pay]) for n in range(2)]
        async def gather(input: str, agent: Runtime) -> str:
            return str([(r.status.value, r.answer, r.error and r.error.code) for r in await asyncio.gather(*(k.run("go", user="u") for k in kids))])
        async def group(input: str, agent: Runtime) -> str:
            async with asyncio.TaskGroup() as g: ts = [g.create_task(k.run("go", user="u")) for k in kids]
            return str([(t.result().status.value, t.result().answer, t.result().error and t.result().error.code) for t in ts])
        l = h.wrap(locals()[shape], id="lead"); w = h.worker([l]); rid = None
        async def step():
            nonlocal rid
            if mode == "inproc":
                r = await (l.run("go", user="u") if rid is None else l.resume(rid, "approve", reviewer="u")); rid = r.run_id
            else:
                if rid is None: rid = (await l.start("go", user="u")).id
                else: await l.resume(rid, "approve", reviewer="u")
                await w.run_once()
            return await runs.get(rid)
        r = await step(); st["a"] = r.awaiting.tool_call.args["amount"]; asked.append("A"); r = await step(); go.set()
        await asyncio.sleep(wait); await runs.claim("sweeper", ["nobody"])
        kid = {c.agent_id: c.status.value for c in runs._runs.values() if c.agent_id == f"kid{st['a']}"}
        while r.awaiting and len(asked) < 6: asked.append("A" if r.awaiting.tool_call.args["amount"] == st["a"] else "B"); r = await step()
        print(f"{shape:7}{point:10}{mode:7} person took {wait}s, hold 1s | A meanwhile {list(kid.values())} | asked {asked} paid {paid} | {r.status.value} {r.output}")
for mode in (sys.argv[1:] or ("worker", "inproc")):
    for shape in ("gather", "group"):
        for p in ("before", "executing"):
            for wait in (0, 2.5):
                try: asyncio.run(asyncio.wait_for(main(shape, p, wait, mode), 20))
                except BaseException as x: print(shape, p, wait, mode, "ERR", type(x).__name__, str(x)[:200])
