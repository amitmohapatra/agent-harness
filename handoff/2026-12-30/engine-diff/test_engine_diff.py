"""Differential: what an unchanged engine's runs record and how they call the store."""
import contextlib, inspect, json, os, re
from datetime import UTC, datetime, timedelta
from pathlib import Path
import pytest
from agents import SQLiteSession
from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm
from trellis import Harness, Settings, Runtime, tool
from trellis.contracts import RunStatus
from trellis.harness.journal import Journal
from trellis.harness.runs import LocalRuns
from trellis.runs import Job
OUT=Path(os.environ["ENGDIFF_OUT"]); paid=[]; crashes=[]
class Crash(BaseException): pass
@tool(side_effects="irreversible")
def pay(amount: int) -> str:
    """Pay an invoice."""
    paid.append(amount); return f"paid {amount}"
@tool(side_effects="write")
def book(amount: int) -> str:
    """Book an amount."""
    paid.append(amount); return f"booked {amount}"
@tool(side_effects="read")
def look() -> str:
    """Look at the stock."""
    if crashes: raise crashes.pop()
    return "140 units"
def fnagent(plan):
    async def follow(input, agent: Runtime):
        rs=[str(await agent.tools.call(n, **a)) for n,a in plan]
        return "Done. "+(rs[-1] if rs else "")
    return follow
@contextlib.asynccontextmanager
async def on(engine, runs, tmp, plan):
    async with Harness(config=Settings(host_execution="allow"), runs=runs) as h:
        opts={}
        name=engine
        if engine=="openai-session": name="openai_agents"; opts={"session":SQLiteSession("s",tmp/"s.db")}
        if engine in("function","nested"):
            a=arm(h.wrap(fnagent(plan),id="desk" if engine=="function" else "child"),[pay,book,look])
            if engine=="nested":
                kid=a
                async def lead(input, agent: Runtime): return str((await kid.run(input,user="ada")).answer)
                a=h.wrap(lead,id="desk")
            yield a,{} ; return
        target,given=await ARMS[name](h,[pay,book,look],tmp,plan,seen=[])
        yield arm(h.wrap(target,id="desk",framework_options=options_of(target)),given),opts
def norm(x, tmp):
    s=json.dumps(x,sort_keys=True,default=str)
    s=s.replace(str(tmp),"TMP")
    s=re.sub(r"\d{4}-\d\d-\d\dT[\d:.]+(\+00:00|Z)?","TIME",s)
    s=re.sub(r"(run_|task_|conv_|msg_|resp_|call_|session_|int_|toolu_|lc_run--)[0-9a-zA-Z_-]{6,}",r"\1ID",s)
    s=re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}","UUID",s)
    s=re.sub(r"\b[0-9a-f]{16,64}\b","HEX",s)
    s=re.sub(r"\b\d+\.\d{3,}(e-\d+)?\b","FLOAT",s); s=re.sub(r"\b1[78]\d{8,}\b","EPOCH",s)
    return re.sub(r"127\.0\.0\.1:\d+","HOST",s)
def count(monkeypatch, calls, dumps):
    for n,f in inspect.getmembers(LocalRuns):
        if n.startswith("_") or not inspect.iscoroutinefunction(f): continue
        def mk(n,f):
            async def w(self,*a,**k): calls.append(n); return await f(self,*a,**k)
            return w
        monkeypatch.setattr(LocalRuns,n,mk(n,f))
    d=Journal.dump
    def dump(self,*a,**k):
        r=d(self,*a,**k); dumps.append(json.loads(json.dumps(r,default=str))); return r
    monkeypatch.setattr(Journal,"dump",dump)
ENG=["function","nested","react","langgraph","middleware","graph","deepagents","react-deep","openai_agents","openai-sandbox","openai-session","claude_agent_sdk","kimi"]
@pytest.mark.parametrize("engine",ENG)
@pytest.mark.parametrize("scenario",["pause","reject","cancel","pause_restart","crash","turns"])
async def test_diff(engine,scenario,tmp_path,monkeypatch):
    paid.clear(); crashes.clear(); runs=LocalRuns(); calls=[]; dumps=[]; out=[]
    count(monkeypatch,calls,dumps)
    if scenario=="crash": monkeypatch.setenv("TRELLIS_TEST_WRITES_UNASKED","1")
    plan=[("pay",{"amount":5})]
    def said(r): out.append([str(r.status),str(r.answer),str(r.error and (r.error.code,r.error.message))])
    if scenario in("pause","reject","cancel"):
        async with on(engine,runs,tmp_path,plan) as (a,o):
            p=await a.run("pay it",user="ada",thread="t",framework_options=o or None); said(p)
            if p.status is RunStatus.PAUSED: said(await a.resume(p.run_id,{"pause":"approve"}.get(scenario,scenario),reviewer="ada"))
    elif scenario=="pause_restart":
        async with on(engine,runs,tmp_path,plan) as (a,o):
            p=await a.run("pay it",user="ada",thread="t",framework_options=o or None); said(p)
        async with on(engine,runs,tmp_path,plan) as (a,o):
            try: said(await a.resume(p.run_id,"approve",reviewer="ada"))
            except Exception as e: out.append([type(e).__name__,str(e)])
    elif scenario=="crash":
        crashes[:]=[Crash()]; plan=[("book",{"amount":5}),("look",{})]
        async with on(engine,runs,tmp_path,plan) as (a,o):
            h=await a.start("book it",user="ada",thread="t"); c=await runs.claim("w",["desk"])
            with contextlib.suppress(BaseException): await a.execute(Job(record=c.run,worker_id="w",lease_seconds=60,store=runs))
        crashes.clear(); runs._leases[h.id]=("w",datetime.now(UTC)-timedelta(seconds=1))
        async with on(engine,runs,tmp_path,plan) as (a,o): out.append(await a.harness.worker([a]).run_once())
        r=await runs.get(h.id); out.append([str(r.status),str(r.output),str(r.error and r.error.code)])
    else:
        for q in("one","two","three"):
            async with on(engine,runs,tmp_path,[("look",{})]) as (a,o): said(await a.run(q,user="ada",thread="t",framework_options=o or None))
    def strip(j):
        eng=j.pop("engine",None); w=j.pop("waiting",None)
        return [eng,w]+[strip(c) for c in (j.get("children") or {}).values()]
    data=[strip(d) for d in dumps]
    objs=sum(1 for p in runs._payload_root.rglob("*") if p.is_file())
    (OUT/f"{engine}-{scenario}.json").write_text(json.dumps({"calls":calls,"paid":paid,"out":norm(out,tmp_path),"objects":objs,"journals":[norm(d,tmp_path) for d in dumps]},indent=1))
    (OUT/f"{engine}-{scenario}.engine").write_text(json.dumps(data))
