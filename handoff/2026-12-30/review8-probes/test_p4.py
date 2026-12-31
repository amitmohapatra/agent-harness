"""real rolling: each phase its own process and tree; state on disk. SHAPE, PHASE, CHG"""
import pickle
from pathlib import Path
from test_p1 import *
from test_p1 import _reset,_busy,_paused
for n in list(globals()):
    if n.startswith("test_") and callable(globals()[n]): del globals()[n]
SH=os.environ["SHAPE"]; PH=int(os.environ["PHASE"]); D=Path("/tmp/rev8/roll2")/os.environ["NAME"]; D.mkdir(parents=True,exist_ok=True); (D/"pl").mkdir(exist_ok=True)
OWN={"_payloads","_payload_root","_lock","artifacts","schedules","path","_depth"}
CH=os.environ.get("CHG")=="1"
@contextlib.asynccontextmanager
async def two(runs,turns,printer):
    async with Harness(config=Settings(),runs=runs) as h:
        kid=arm(h.wrap(printer,id="printer"),[publish])
        async def twice(input: str, agent: Runtime) -> str:
            """Publish a report."""
            await gate[-1].wait()
            first=await agent.tools.call(publish,topic="draft")
            return f"{first}, {(await kid.run(input,user=USER)).answer}"
        task=arm(h.wrap(twice,id="publisher"),[publish])
        yield h.wrap(ReAct("You help.",Model(turns=turns),subagents=[task]),id="chat")
@contextlib.asynccontextmanager
async def mids(runs,child):
    async with Harness(config=Settings(),runs=runs) as h:
        kid=arm(h.wrap(child,id="child"),[pay])
        async def mid(input: str, agent: Runtime) -> str:
            a=await agent.ask("Go on?"); return f"{a} {(await kid.run('go',user='ada')).answer}"
        yield h.wrap(middle(h.wrap(mid,id="middle")),id="lead")
async def ans(a,run_id,who,d="approve",**k):
    try: r=await a.resume(run_id,d,reviewer=who,**k); show("ANSWER TAKEN",r.status,r.answer,r.error and r.error.code)
    except Exception as e: show("answer refused:",type(e).__name__)
async def test_phase(monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME",str(D/"files")); runs=LocalRuns(payload_root=D/"pl")
    if (D/"s.pkl").exists(): vars(runs).update(pickle.loads((D/"s.pkl").read_bytes()))
    monkeypatch.setattr(background,"idle",_busy); gate[-1].set() if PH else None
    if SH=="task":
        if PH==0:
            async with two(runs,[PUBLISH,"Started."],publisher()) as a: await started(runs,a)
        elif PH==1:
            async with two(runs,["Noted."]*6,publisher()) as a:
                r=await chatted(a,"How?"); show("turn",r.status,r.answer,str(r.error)[:300]); await ans(a,await asking(runs),USER)
                async def pr(): return bool([s async for s in runs.iterate(agent_id="printer",status=RunStatus.PAUSED)]) and await _paused(runs)
                await until(pr)
        else:
            async with two(runs,["Noted."]*6,publishes() if CH else publisher()) as a:
                await chatted(a,"now?"); await ans(a,await asking(runs),USER); await asyncio.sleep(1)
        show("open",await open_runs(runs),"task",(await task_of(runs)).output)
    if SH=="chat":
        if PH==0:
            async with chat(runs,[PUBLISH,"Started."]) as a: await started(runs,a)
        elif PH==1:
            async with chat(runs,["Noted."]*6) as a: await chatted(a,"how?"); await asking(runs)
        else:
            async with chat(runs,["Noted."]*6,changed=publishes() if CH else None) as a: await ans(a,await asking(runs),USER); await asyncio.sleep(1)
        show("open",await open_runs(runs),"task",(await task_of(runs)).output)
    if SH=="late":
        async with Harness(config=Settings(),runs=runs) as h:
            async def task(input: str, agent: Runtime) -> str:
                """Publish a report."""
                await gate[-1].wait()
                kid=arm(h.agents.get("late") or h.wrap(publisher(),id="late"),[publish])
                return f"DONE: {(await kid.run(input,user=USER)).answer}"
            a=h.wrap(ReAct("You help.",Model(turns=[PUBLISH,"Started."] if PH==0 else ["Noted."]*6),subagents=[h.wrap(task,id="publisher")]),id="chat")
            if PH==0: await started(runs,a)
            if PH==1: r=await chatted(a,"how?"); show("the chat's question to its client, payload:",r.interrupt.payload)
            if PH==2: await ans(a,await asking(runs),USER); await asyncio.sleep(1)
        show("open",await open_runs(runs),"task",(await task_of(runs)).output)
    if SH=="mid":
        async with mids(runs,react() if CH and PH==2 else pays()) as l:
            if PH==0: await l.start("go",user="ada"); await l.harness.worker([l]).run_once()
            [rid]=[s.run_id async for s in runs.iterate(agent_id="lead")]
            if PH==1: await ans(l,rid,"ada","answer",answer="yes"); await dying(runs,l,monkeypatch,2)
            if PH==2:
                await l.harness.worker([l]).run_once(); await ans(l,rid,"ada"); await l.harness.worker([l]).run_once()
            r=await record_of(runs,rid); show(r.status,r.output,r.error and r.error.code,"paid",paid,await open_runs(runs))
    (D/"s.pkl").write_bytes(pickle.dumps({k:v for k,v in vars(runs).items() if k not in OWN|{"_payload_root"}}))
