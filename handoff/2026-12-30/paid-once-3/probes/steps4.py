"""Where the approved payment of A stands as the parent's pause (B's question) takes its snapshot x when A goes on."""
import asyncio, sys, logging, collections, contextlib
from typing import Any
from trellis import Harness, Hooks, Runtime, Settings, tool, current
from trellis.contracts import RunStatus
from trellis.harness.runs import LocalRuns
from tests.support.arm import arm
from tests.support.models import ScriptedChat
from tests.support.openai_model import ScriptedModel
from trellis import ReAct
from tests.support.models import Script
class PayScript(Script):
    def reply(self, body):
        said = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        self.turns = [str(said[-1]) if said else ("pay", {"amount": self.n})]
        return super().reply(body)
class PayModel(ScriptedModel):
    def _next(self, input, system):
        said = [i["output"] for i in input if isinstance(i, dict) and i.get("type") == "function_call_output"]
        self.turns = [str(said[-1]) if said else ("pay", {"amount": self.n})]
        return super()._next(input, system)
logging.disable(logging.CRITICAL)
POINTS = ["resuming", "resumed", "before", "saving", "executing", "after", "recorded"]
WHENS = ["upload", "written", "next", "late", "never"]
class S:
    def __init__(s, point, when):
        s.point, s.when, s.armed = point, when, False; s.a = None; s.stuck = None
        s.reached, s.go = asyncio.Event(), asyncio.Event()
    async def at(s, point):
        if s.armed and point == s.point and not s.reached.is_set():
            s.reached.set()
            if point == "saving":  # a pause may wait for this save: a slow store, not a dead one
                with contextlib.suppress(TimeoutError): await asyncio.wait_for(s.go.wait(), .5)
            else: await s.go.wait()
async def turns(n=300):
    for _ in range(n): await asyncio.sleep(0)
async def run(shape, point, when):
    inproc = MODE == 'inproc'
    s = S(point, when); paid = []; asked = collections.Counter(); up = []
    def mine():
        c = current(); return c is not None and (f"kid{s.a}" == c.agent_id or shape.startswith("direct"))
    class Runs(LocalRuns):
        async def resume(self, r, **k):
            kid = self._runs[r.run_id].agent_id == f"kid{s.a}"
            if kid: await s.at("resuming")
            f = await super().resume(r, **k)
            if kid: await s.at("resumed")
            return f
        async def start(self, st, **k):
            f = await super().start(st, **k)
            if s.armed and st.agent_id == f"kid{1-s.a}": await asyncio.wait_for(s.reached.wait(), 2)
            return f
        async def heartbeat(self, *a, **k):
            c = current()
            if mine() and c.replay.journal.started: await s.at("saving")
            return await super().heartbeat(*a, **k)
        async def pause(self, i, **k):
            return await super().pause(i, **k)
    runs = Runs(); put = runs.artifacts.put_payload
    async def put_payload(run_id, data, **k):
        c = current()
        if s.armed and s.when == "upload" and s.reached.is_set() and not s.go.is_set() and (c is None or (c.parent is None and c.pending is not None)):
            s.go.set(); await turns()
        return await put(run_id, data, **k)
    runs.artifacts.put_payload = put_payload
    @tool(side_effects="irreversible")
    async def pay(amount: int) -> str:
        """Pay (amount: units)."""
        paid.append(amount)
        if amount == s.a: await s.at("executing")
        return f"paid {amount}"
    async with Harness(config=Settings(), runs=runs) as h:
        class H(Hooks):
            async def after_tool(self, call, outcome):
                if call.args == {"amount": s.a} and call.tool == "pay": await s.at("after")
                return outcome
        def pays(n):
            async def kid(input: str, agent: Runtime) -> str:
                if n == s.a: await s.at("before")
                r = str(await agent.tools.call("pay", amount=n))
                if n == s.a: await s.at("recorded")
                return r
            return kid
        def made(n):
            k = KID
            if k == "func": return pays(n)
            if k == "react":
                sc = PayScript([]); sc.n = n; return ReAct(system_prompt="p", model=ScriptedChat(script=sc))
            if k == "openai":
                import agents; m = PayModel([]); m.n = n; return agents.Agent(name="k", model=m)
            from langgraph.graph import START, MessagesState, StateGraph
            from langchain_core.messages import AIMessage
            async def node(state): return {"messages": [AIMessage(str(await current().tools.call("pay", amount=n)))]}
            def snode(state): return {"messages": [AIMessage(str(asyncio.run(current().tools.call("pay", amount=n))))]}
            g = StateGraph(MessagesState); g.add_node("n", snode if "sync" in k else node); g.add_edge(START, "n")
            from langgraph.checkpoint.memory import InMemorySaver
            return g.compile(checkpointer=InMemorySaver() if "ck" in k else None)
        kids = [arm(h.wrap(made(n), id=f"kid{n}", hooks=[H()]), [pay]) for n in range(2)]
        async def call(n, agent):
            r = await kids[n].run("go", user="u"); return f"[{r.status.value} {r.answer} err={r.error and r.error.code}]"
        async def direct(n, agent):
            if n == s.a: await s.at("before")
            elif s.armed: await asyncio.wait_for(s.reached.wait(), 2)
            r = str(await agent.tools.call("pay", amount=n))
            if n == s.a: await s.at("recorded")
            return r
        one = direct if shape.startswith("direct") else call
        async def gather(input: str, agent: Runtime) -> str:
            return " | ".join(await asyncio.gather(*(one(n, agent) for n in range(2))))
        async def group(input: str, agent: Runtime) -> str:
            async with asyncio.TaskGroup() as g: ts = [g.create_task(one(n, agent)) for n in range(2)]
            return " | ".join(t.result() for t in ts)
        lead = h.wrap(group if shape.endswith("group") else gather, id="lead", hooks=[H()])
        if shape.startswith("direct"): lead = arm(lead, [pay])
        w = h.worker([lead]); res = None
        rid = None if inproc else (await lead.start("go", user="u")).id
        async def attempt():
            nonlocal rid, res
            if inproc:
                res = await asyncio.wait_for(lead.run("go", user="u") if rid is None else lead.resume(rid, "approve", reviewer="u"), 5); rid = res.run_id
            else: await asyncio.wait_for((h.worker([lead]) if MODE == "workers" else w).run_once(), 5)
            await turns()
            return await runs.get(rid)
        def lapse():
            from datetime import UTC, datetime, timedelta
            for i,(w_,_) in list(runs._holds.items()):
                if not h.holds.holds(i): runs._holds[i] = (w_, datetime.now(UTC) - timedelta(seconds=1))
            for x in runs._runs.values():  # running, held by nobody at all
                if x.status.value == "RUNNING" and x.run_id not in runs._leases and x.run_id not in runs._holds and not h.holds.holds(x.run_id) and x.parent_run_id: orphan.append(x.agent_id)
            runs._expire_leases(datetime.now(UTC))
        orphan = []
        r = await attempt(); n = 0
        while r.status is RunStatus.PAUSED and n < 8:
            
            if LAPSE:
                await asyncio.sleep(0.05); lapse()
            amt = r.awaiting.tool_call.args["amount"]; asked[amt] += 1; n += 1
            if not inproc: await lead.resume(rid, "approve", reviewer="u")
            if n == 1:
                s.a = amt; s.armed = True; r = await attempt()
                if not s.reached.is_set(): return "NOT REACHED", asked, paid, r.output
                if s.when == "written": s.go.set(); await turns()
            else:
                if s.when == "next" and not s.go.is_set():
                    t = asyncio.create_task(attempt())
                    for _ in range(40): await asyncio.sleep(0)
                    s.go.set(); r = await t
                else: r = await attempt()
        if s.when == "late": s.go.set(); await turns()
        r = await runs.get(rid)
        for _ in range(3): await turns()
        open_ = [f"{x.agent_id}:{x.status.value}" for x in runs._runs.values() if not x.final]
        me = asyncio.current_task(); left = [t for t in asyncio.all_tasks() if t is not me]
        for t in left: t.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        A, B = s.a, 1 - s.a
        OPEN[0] = (' LEFT '+','.join(open_) if open_ else '') + (' ORPHAN' if orphan else '')
        return r.status.value + (f" {r.error.message[:60]}" if r.error else ""), {0: asked[A], 1: asked[B]}, [int(p == B) for p in paid], str(r.output).replace(f'paid {A}', 'paid A').replace(f'paid {B}', 'paid B').replace('pay was interrupted by a crash; it may or may not have taken effect: check before calling it again', 'UNKNOWN')
LAPSE = __import__('os').environ.get('LAPSE') == '1'; OPEN = ['']
MODE = sys.argv[1]; del sys.argv[1]
KID = __import__('os').environ.get('KID', 'func')
async def main():
    for shape in sys.argv[1].split(","):
        for p in (sys.argv[2].split(",") if len(sys.argv) > 2 else POINTS):
            if shape.startswith("direct") and p.startswith("resum"): continue
            if MODE == 'inproc' and p == 'saving': continue
            for w in WHENS:
                try: s, asked, paid, out = await asyncio.wait_for(run(shape, p, w), 20)
                except Exception as e: print(shape, p, w, "ERR", type(e).__name__, str(e)[:200]); continue
                f = (" ASKED-AGAIN" if max(asked.values()) > 1 else "") + (" PAID-TWICE" if len(set(paid)) < len(paid) else "") + (" NOT-PAID" if 0 not in paid and 'UNKNOWN' not in str(out) else "")
                print(f"{shape:12} {p:10} {w:8} askA={asked[0]} paidA={paid.count(0)} askB={asked[1]} paidB={paid.count(1)} {s}{f} :: {str(out)[:150]}{OPEN[0]}")
asyncio.run(main())
