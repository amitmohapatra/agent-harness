import asyncio, logging, faulthandler, sys, time
import tests.integration.test_paid_once as T
from trellis import Harness, Settings
from trellis.harness import admission
import trellis.harness.subagents as SA, trellis.harness.runtime as RT
from langchain_core.messages import AIMessage
logging.disable(logging.CRITICAL)
faulthandler.dump_traceback_later(45, exit=True)
LOG=[]
def note(*a): LOG.append(" ".join(map(str,a)))
_w=SA._waits_with
async def w(agent,parent,run_id):
    note("waits in",agent.id,"att",parent.attempt,"closed",parent.closed)
    try: await _w(agent,parent,run_id)
    except BaseException as e: note("waits RAISED",agent.id,type(e).__name__); raise
    finally:
        r=T_runs[0]._runs[run_id]; note("waits out",agent.id,r.status.value,r.awaiting and r.awaiting.question[:12])
SA._waits_with=w
_c=SA._continued
async def c(agent,parent,record,branch):
    note("cont",agent.id,"att",parent.attempt,record.status.value,record.awaiting and record.awaiting.question[:12],"kept",(k:=parent.replay.journal.children.get(record.run_id)) and (k.whole,k.pending is not None))
    try: r=await _c(agent,parent,record,branch)
    except BaseException as e: note("cont-",agent.id,parent.attempt,type(e).__name__,str(e)[:90]); raise
    note("cont=",agent.id,parent.attempt,r.status.value,r.answer,r.error and r.error.message[:90]); return r
SA._continued=c
T_runs=[None]
async def main():
    T.PAID.clear(); LOG.clear(); admission.ADMISSION=admission.Admission()
    runs=T_runs[0]=T.Slow()
    async with Harness(config=Settings(),runs=runs) as h:
        def called(kid):
            def node(state): return {"messages":[AIMessage(str(asyncio.run(kid.run("go",user="ada")).answer))]}
            return node
        lead=h.wrap(T._graph(*(called(k) for k in T.payers(h,3)),keeps=False),id="lead")
        r=await lead.run("go",user="ada"); asked=[]
        while r.interrupt and len(asked)<9:
            asked.append(r.interrupt.tool_call.args["amount"]); note("ASK",asked[-1],T.PAID); r=await lead.resume(r.run_id,"approve",reviewer="ada")
        note("END",r.status.value,r.answer,T.PAID)
    return sorted(asked)==sorted(T.PAID)==[0,1,2]
for i in range(int(sys.argv[1])):
    t=time.time(); ok=asyncio.run(asyncio.wait_for(main(),25))
    faulthandler.dump_traceback_later(45, exit=True)
    if not ok: print("iter",i); print("\n".join(LOG),flush=True); break
else: print("all ok")
