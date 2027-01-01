"""Sub-agents called from threads, each with an event loop of its own: sync graph nodes / to_thread in a function. Random delays."""
import asyncio, sys, logging, random, collections, time
from tests.support.arm import arm
import tests.integration.test_paid_once as T
from langchain_core.messages import AIMessage
from trellis import Harness, Runtime, Settings, tool, current
from trellis.harness.runs import LocalRuns
from trellis.harness import admission
sys.setswitchinterval(1e-6); logging.disable(logging.CRITICAL)
PAID = []
@tool(side_effects="irreversible")
async def pay(amount: int) -> str:
    """Pay (amount: units)."""
    await asyncio.sleep(random.choice([0, 0, .002, .01])); PAID.append(amount); await asyncio.sleep(random.choice([0, .005])); return f"paid {amount}"
async def one(shape, n):
    PAID.clear(); admission.ADMISSION = admission.Admission()
    async with Harness(config=Settings(), runs=LocalRuns()) as h:
        def mkkid(i):
            async def kid(input: str, agent: Runtime) -> str:
                await asyncio.sleep(random.random() * .005)
                a = await agent.tools.call("pay", amount=i); q = await agent.ask(f"sure {i}?"); return f"{a} {q}"
            return arm(h.wrap(kid, id=f"kid{i}"), [pay])
        ks = [mkkid(i) for i in range(n)]
        if shape == "func":
            async def lead(input: str, agent: Runtime) -> str:
                d = await asyncio.gather(*(asyncio.to_thread(lambda k=k: asyncio.run(k.run("go", user="u"))) for k in ks)); return " ".join(str(x.answer) for x in d)
            target = lead
        else:
            def called(k):
                def node(state): return {"messages": [AIMessage(str(asyncio.run(k.run("go", user="u")).answer))]}
                return node
            target = T._graph(*(called(k) for k in ks), keeps=shape == "cp")
        l = h.wrap(target, id="lead"); asked = collections.Counter()
        r = await l.run("go", user="u")
        while r.interrupt and sum(asked.values()) < 6 * n:
            i = r.interrupt; asked[i.question if not i.tool_call else f"pay {i.tool_call.args['amount']}"] += 1
            r = await l.resume(r.run_id, "approve" if i.tool_call else "answer", **({} if i.tool_call else {"answer": "yes"}), reviewer="u")
        await asyncio.sleep(.03)
        return r, asked, list(PAID)
async def main():
    for shape in ("func",):
        bad = collections.Counter(); ex = {}; N = int(sys.argv[1]); c, w0 = time.process_time(), time.monotonic()
        for _ in range(N):
            try: r, asked, paid = await asyncio.wait_for(one(shape, 3), 10)
            except TimeoutError: bad["HANG"] += 1; continue
            except BaseException as e: bad[repr(e)[:80]] += 1; continue
            w = []
            if r.status.value != "SUCCESS": w.append("end " + r.status.value + " " + str(r.error and r.error.message)[:90])
            if any(v > 1 for v in asked.values()): w.append("asked twice")
            if len(set(paid)) != len(paid): w.append("PAID TWICE")
            for x in w: bad[x] += 1; ex.setdefault(x, (dict(asked), paid))
        print(shape, "of", N, dict(bad), ex, "cpu/wall %.1f/%.1f" % (time.process_time() - c, time.monotonic() - w0), flush=True)
asyncio.run(main())
