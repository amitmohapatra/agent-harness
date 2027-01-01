"""Worker killed before / after its k-th store write, in any attempt; fresh harness each attempt.
Each kid: pay(n) [approval], then ask. Count questions and payments per kid, and the end."""
import asyncio, sys, logging, collections
from datetime import UTC, datetime, timedelta
from typing import Any
from langchain_core.messages import AIMessage
import paid2 as T
from tests.support.arm import arm
from trellis import Harness, Runtime, Settings, tool
from trellis.harness.runs import LocalRuns
from trellis.runs import Job
logging.disable(logging.CRITICAL)
class Killed(BaseException): pass
PAID = []
st = {}
class S(LocalRuns): pass
def mk(name):
    f = getattr(LocalRuns, name)
    async def w(self, *a, **k):
        if not st.get("live"): return await f(self, *a, **k)
        if st["dead"]: raise Killed
        st["n"] += 1
        if st["n"] == st["k"]:
            if st["after"]: await f(self, *a, **k)
            st["dead"] = True; raise Killed
        r = await f(self, *a, **k)
        return r
    return w
for n in ("start", "pause", "resume", "finish", "heartbeat", "cancel"): setattr(S, n, mk(n))
@tool(side_effects="irreversible")
async def pay(amount: int) -> str:
    """Pay (amount: units)."""
    if st.get("dead"): raise Killed
    PAID.append(amount); await asyncio.sleep(0)
    if st.get("dead"): raise Killed
    return f"paid {amount}"
def kids(h, n):
    def one(i):
        async def kid(input: str, agent: Runtime) -> str:
            a = await agent.tools.call("pay", amount=i); q = await agent.ask(f"sure {i}?"); return f"{a} {q}"
        return arm(h.wrap(kid, id=f"kid{i}"), [pay])
    return [one(i) for i in range(n)]
async def run(shape, n, att, k, after):
    PAID.clear(); runs = S(); asked = collections.Counter(); rid = None; log = []
    st.clear(); st.update(live=False, dead=False, n=0, k=0, after=after)
    from langgraph.checkpoint.memory import InMemorySaver
    for step in range(20):
        async with Harness(config=Settings(), runs=runs) as h:
            lead = SHAPES[shape](h, kids(h, n))
            if rid is None: rid = (await lead.start("go", user="u")).id
            rec = await runs.get(rid)
            if rec.status.value == "PAUSED":
                i = rec.awaiting; asked[i.question if not i.tool_call else f"pay {i.tool_call.args['amount']}"] += 1
                await lead.resume(rid, "approve" if i.tool_call else "answer", **({} if i.tool_call else {"answer": "yes"}), reviewer="u")
            elif rec.final: break
            c = await runs.claim("w", ["lead"])
            if c is None: log.append("noclaim"); break
            st.update(live=True, dead=False, n=0, k=k if step == att else -1)
            try: r = await asyncio.wait_for(lead.execute(Job(record=c.run, worker_id="w", lease_seconds=60, store=runs)), 5); log.append(r.status.value)
            except BaseException as e: log.append(type(e).__name__)
            fired = st["dead"]; st["dead"] = st["dead"]; 
            if step == att and not fired: st["nofire"] = True
            # the dead worker's tasks die with it
            if fired:
                me = asyncio.current_task()
                left = [t for t in asyncio.all_tasks() if t is not me and ("child_run" in repr(t) or "run()" in repr(t) or "Agent.run" in repr(t) or "gather" in repr(t))]
                for t in left: t.cancel()
                await asyncio.gather(*left, return_exceptions=True)
            st["live"] = False; st["dead"] = False
            if fired and rid in runs._leases: runs._leases[rid] = ("w", datetime.now(UTC) - timedelta(seconds=1))
            if st.get("nofire"): return None
    rec = await runs.get(rid)
    open_ = [(r.agent_id, r.status.value) for r in runs._runs.values() if not r.final]
    return rec.status.value, rec.output, asked, list(PAID), log, open_
SHAPES = {"gather": T.gathering, "group": T.grouping, "openai": T.modelled, "nest": T.nesting, "graph": T.graphed}
async def main():
    for shape in sys.argv[1].split(","):
        n = 2; total = 0; bad = collections.Counter(); ex = {}
        for after in (False, True):
            for att in range(0, 5):
                for k in range(1, 40):
                    try: got = await asyncio.wait_for(run(shape, n, att, k, after), 30)
                    except TimeoutError: got = ("HANG", None, {}, [], [], [])
                    if got is None: break
                    total += 1; s, out, asked, paid, log, open_ = got
                    w = []
                    if s != "SUCCESS": w.append(f"end {s}")
                    if any(v > 1 for v in asked.values()): w.append("asked twice")
                    if len(set(paid)) != len(paid): w.append("PAID TWICE")
                    if s == "SUCCESS" and open_: w.append("open child")
                    lost = [i for i in range(n) if asked.get(f"pay {i}") and i not in paid]
                    if lost and s != "HANG": w.append("LOST " + ("notice" if "interrupted by a crash" in str(out) else "child-CANCELLED-text" if "ended CANCELLED" in str(out) else "silent" ))
                    for x in w: bad[x] += 1; ex.setdefault(x, (after, att, k, got))
        print(shape, "cases", total, dict(bad)); [print("   ", a, str(b)[:420]) for a, b in ex.items()]
asyncio.run(main())
