"""Worker killed before / after its k-th store write, in any attempt; fresh harness each attempt.
Each kid: pay(n) [approval], then ask. Count questions and payments per kid, and the end."""
import asyncio, contextlib, threading, sys, logging, collections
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
ACTIVE = []
def sync_nodes(h, ks):
    """A graph's sync nodes, in threads, each calling its sub-agent in a loop of its own."""
    def called(kid):
        def node(state):
            ACTIVE.append(1)
            try: done = asyncio.run(kid.run("go", user="ada"))
            finally: ACTIVE.pop()
            return {"messages": [AIMessage(str(done.answer if done.error is None else done.error.message))]}
        return node
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import START, MessagesState, StateGraph
    g = StateGraph(MessagesState)
    for i, k in enumerate(ks): g.add_node(f"n{i}", called(k)); g.add_edge(START, f"n{i}")
    g.add_node("said", lambda state: {"messages": [AIMessage(" ".join(m.content for m in state["messages"] if m.type == "ai"))]})
    g.add_edge([f"n{i}" for i in range(len(ks))], "said")
    return h.wrap(g.compile(checkpointer=InMemorySaver()), id="lead")
def sync_kids(h, n):
    """Sub-agents that are graphs whose payment is made in a sync node, in a thread."""
    from langgraph.graph import START, MessagesState, StateGraph
    from trellis import current
    def one(i):
        def pays(state):
            ACTIVE.append(1)
            try: return {"messages": [AIMessage(str(asyncio.run(current().tools.call("pay", amount=i))))]}
            finally: ACTIVE.pop()
        async def asks(state): return {"messages": [AIMessage(f"{state['messages'][-1].content} {await current().ask(f'sure {i}?')}")]}
        g = StateGraph(MessagesState); g.add_node("pays", pays); g.add_node("asks", asks); g.add_edge(START, "pays"); g.add_edge("pays", "asks")
        return arm(h.wrap(g.compile(), id=f"kid{i}"), [pay])
    return [one(i) for i in range(n)]
def in_background(h, ks):
    """A turn that starts each sub-agent's run in the background, asks their questions as its own, hands each answer on, and says what came of them."""
    from trellis.harness import background
    from trellis import current
    @tool(side_effects="read")
    async def begin(n: int) -> str:
        """Begin a task (n: which)."""
        return (await background.start(current(), ks[n], f"kid{n}", "go", {}))["run_id"]
    async def lead(input: str, agent: Runtime) -> str:
        ids = [str(await agent.tools.call("begin", n=i)) for i in range(len(ks))]
        said = {}
        while len(said) < len(ids):
            if st.get("dead"): raise Killed
            for i, rid in enumerate(ids):
                rec = await agent.agent.harness.runs.get(rid)
                if rec.final: said[i] = str(rec.output if rec.error is None else rec.error.message); continue
                if rec.status.value != "PAUSED": continue
                answer = await background.ask(agent, rec)
                if answer is not None: await background.answered(agent.agent, ks[i], rec, answer)
            await asyncio.sleep(0)
        return " ".join(said[i] for i in sorted(said))
    return arm(h.wrap(lead, id="lead"), [begin])
async def run(shape, n, att, k, after):
    PAID.clear(); runs = S(); asked = collections.Counter(); rid = None; log = []
    st.clear(); st.update(live=False, dead=False, n=0, k=0, after=after)
    h = None
    async def closed():
        with contextlib.suppress(BaseException): await asyncio.wait_for(h.aclose(), 5)
    try:
      for step in range(24):
        if h is None: h = Harness(config=Settings(), runs=runs); lead = SHAPES[shape](h, (sync_kids if shape == "synckid" else kids)(h, n))
        st["live"] = False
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
        fired = st["dead"]
        if fired:  # the dead process's tasks and threads die with it
            me = asyncio.current_task()
            left = [t for t in asyncio.all_tasks() if t is not me and any(w in repr(t) for w in ("child_run", "run()", "Agent.run", "gather", "_work", "heartbeat", "hold"))]
            for t in left: t.cancel()
            await asyncio.gather(*left, return_exceptions=True)
            for _ in range(300):
                if not ACTIVE: break
                await asyncio.sleep(.01)
            else: log.append("THREAD-LEFT")
            await closed(); h = None
            st["live"] = False; st["dead"] = False
            if rid in runs._leases: runs._leases[rid] = ("w", datetime.now(UTC) - timedelta(seconds=1))
            if shape == "bg": runs._expire_leases(datetime.now(UTC) + timedelta(hours=1))
        elif step == att: return None
      rec = await runs.get(rid)
      if shape == "bg": await asyncio.sleep(.01)
      open_ = [(r.agent_id, r.status.value) for r in runs._runs.values() if not r.final]
      return rec.status.value, rec.output, asked, list(PAID), log, open_
    finally:
        st["live"] = False
        if h is not None: await closed()
SHAPES = {"gather": T.gathering, "group": T.grouping, "openai": T.modelled, "nest": T.nesting, "graph": T.graphed, "sync": sync_nodes, "synckid": T.gathering, "bg": in_background}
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
                    if lost and s != "HANG": w.append("LOST " + ("notice" if "interrupted by a crash" in str(out) or "its holder stopped" in str(out) or "nobody took the run up" in str(out) else "child-CANCELLED-text" if "ended CANCELLED" in str(out) else "silent" ))
                    for x in w: bad[x] += 1; ex.setdefault(x, (after, att, k, got))
        print(shape, "cases", total, dict(bad)); [print("   ", a, str(b)[:420]) for a, b in ex.items()]
asyncio.run(main())
