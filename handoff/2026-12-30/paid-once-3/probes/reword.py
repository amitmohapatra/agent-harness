"""A child whose MODEL words the payment anew each time it is asked (note differs): cut at POINT by B's question. Paid how often?"""
import asyncio, sys, logging
import agents
from trellis import Harness, Runtime, Settings, tool, ReAct
from trellis.harness.runs import LocalRuns
from tests.support.arm import arm
from tests.support.openai_model import ScriptedModel
from tests.support.models import ScriptedChat, Script
logging.disable(logging.CRITICAL)
async def main(kind, point, shape):
    reached, go = asyncio.Event(), asyncio.Event(); paid = []; asked = []; st = dict(on=False, n=0)
    def turn(said):
        if said: return str(said[-1])
        st["n"] += 1; return ("pay", {"amount": 7, "note": f"wording {st['n']}"})
    class OM(ScriptedModel):
        def _next(self, input, system):
            self.turns = [turn([i["output"] for i in input if isinstance(i, dict) and i.get("type") == "function_call_output"])]; return super()._next(input, system)
    class SC(Script):
        def reply(self, body): self.turns = [turn([m["content"] for m in body["messages"] if m["role"] == "tool"])]; return super().reply(body)
    async def at(p):
        if st["on"] and p == point and not reached.is_set(): reached.set(); await go.wait()
    class Runs(LocalRuns):
        async def resume(self, r, **k):
            f = await super().resume(r, **k)
            if f.agent_id == "a": await at("resumed")
            return f
    @tool(side_effects="irreversible")
    async def pay(amount: int, note: str) -> str:
        """Pay (amount: units; note: what for)."""
        paid.append(note); await at("executing"); return f"paid {amount}"
    async with Harness(config=Settings(), runs=Runs()) as h:
        m = ReAct(system_prompt="p", model=ScriptedChat(script=SC([]))) if kind == "react" else agents.Agent(name="k", model=OM([]))
        a = arm(h.wrap(m, id="a"), [pay])
        async def bb(input: str, agent: Runtime) -> str: await reached.wait(); return await agent.ask("B?")
        b = h.wrap(bb, id="b")
        async def lead(input: str, agent: Runtime) -> str:
            if not st["on"]: return str((await a.run("go", user="u")).answer)
            if shape == "gather": return str([r.answer for r in await asyncio.gather(a.run("go", user="u"), b.run("go", user="u"))])
            async with asyncio.TaskGroup() as g: ts = [g.create_task(k.run("go", user="u")) for k in (a, b)]
            return str([t.result().answer for t in ts])
        l = h.wrap(lead, id="lead"); r = await l.run("go", user="u"); st["on"] = True
        while r.interrupt and len(asked) < 6:
            i = r.interrupt; asked.append(i.tool_call.args["note"] if i.tool_call else i.question)
            r = await l.resume(r.run_id, *(("approve",) if i.tool_call else ("answer",)), **({} if i.tool_call else {"answer": "y"}), reviewer="u")
        go.set(); await asyncio.sleep(.1)
        print(f"{kind:7}{shape:7}{point:10} asked {asked} PAID {paid} {r.status.value} {str(r.answer)[:120]}")
for kind in ("openai", "react"):
    for shape in ("gather", "group"):
        for p in ("resumed", "executing"):
            try: asyncio.run(asyncio.wait_for(main(kind, p, shape), 10))
            except BaseException as x: print(kind, shape, p, "ERR", type(x).__name__, str(x)[:200])
