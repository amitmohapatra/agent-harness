"""The pause waits for a save already sent (kind=progress: A's start; kind=spending: a spending save, which main waits for):
what stops the run in that wait (event=none|cancel|limit|release) leaves. Then it is worked on until it ends."""
import asyncio, sys, logging, time
from trellis import Harness, Runtime, Settings, tool, current
from trellis.harness import budget
from trellis.harness.runs import LocalRuns
from tests.support.arm import arm
logging.disable(logging.CRITICAL)
async def main(kind, event):
    armed = False; held = asyncio.Event(); reached = asyncio.Event(); first = None; paid = []; asked = []
    class Runs(LocalRuns):
        async def start(self, s, **k):
            f = await super().start(s, **k)
            if armed and s.agent_id == f"kid{1-first}": await (reached if kind == "progress" else asyncio.sleep(0) and reached).wait() if kind == "progress" else None
            return f
        async def heartbeat(self, *a, **k):
            c = current()
            mine = c and c.agent_id == f"kid{first}" and c.replay.journal.started if kind == "progress" else "_send_spent" in repr(asyncio.current_task())
            if armed and not held.is_set() and mine:
                held.set(); reached.set(); await asyncio.sleep(.8)
            return await super().heartbeat(*a, **k)
    runs = Runs()
    @tool(side_effects="irreversible")
    async def pay(amount: int) -> str:
        """Pay (amount: units)."""
        paid.append(amount); return f"paid {amount}"
    async with Harness(config=Settings(), runs=runs) as h:
        def pays(n):
            async def kid(input: str, agent: Runtime) -> str:
                return str(await agent.tools.call("pay", amount=n))
            return kid
        kids = [arm(h.wrap(pays(n), id=f"kid{n}"), [pay]) for n in range(2)]
        async def lead(input: str, agent: Runtime) -> str:
            if armed and kind == "spending" and not held.is_set():
                budget.account(agent, model="m", input_tokens=1, output_tokens=1); await held.wait()
            return str([(r.status.value, r.answer) for r in await asyncio.gather(*(k.run("go", user="u") for k in kids))])
        l = h.wrap(lead, id="lead"); rid = (await l.start("go", user="u", **({"run_timeout": .6} if event == "limit" else {}))).id
        w = h.worker([l]); await w.run_once(); r = await runs.get(rid); first = r.awaiting.tool_call.args["amount"]
        asked.append(first); await l.resume(rid, "approve", reviewer="u"); armed = True
        t = asyncio.create_task(w.run() if event == "release" else w.run_once()); await held.wait(); await asyncio.sleep(.1); t0 = time.monotonic()
        r = await runs.get(rid); before = r.status.value
        if event == "cancel": await l.cancel(rid, reason="no more")
        if event == "release": w.stop(); w.stop()
        await asyncio.wait({t}, timeout=5); took = time.monotonic() - t0
        r = await runs.get(rid); mid = r.status.value
        for _ in range(6):
            r = await runs.get(rid)
            if r.final: break
            if r.awaiting: asked.append(r.awaiting.tool_call.args["amount"]); await l.resume(rid, "approve", reviewer="u")
            await asyncio.wait_for(h.worker([l]).run_once(), 5)
        r = await runs.get(rid); await asyncio.sleep(.05)
        left = [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]
        A = lambda xs: ["A" if x == first else "B" for x in xs]
        kids_ = {("A" if c.agent_id == f"kid{first}" else "B"): c.status.value for c in runs._runs.values() if c.agent_id != "lead"}
        print(f"{kind:9}{event:8} in wait:{before} took {took:.1f}s then:{mid} end:{r.status.value} asked {A(asked)} paid {A(paid)} kids {dict(sorted(kids_.items()))} tasks left {len(left)}")
import os
for k in os.environ.get("K","progress,spending").split(","):
    for e in os.environ.get("E","none,cancel,limit,release").split(","):
        try: asyncio.run(asyncio.wait_for(main(k, e), 20))
        except BaseException as x: print(k, e, "ERR", type(x).__name__, str(x)[:150])
