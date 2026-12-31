import os
import ec
from ec import *
from ec import _reset, _function
from tests.support.adapters import ARMS
V=sorted(k for k in ARMS)
def other(v): return "openai_agents" if v in("react","langgraph","deepagents","graph","react-deep","middleware","swarm") else "react"
@pytest.mark.parametrize("v",V)
async def test_v_paused(runs,tmp_path,v):
    run_id=await paused_on(v,runs,tmp_path)
    for o in ("function",other(v)):
        async with on(o,runs,tmp_path,PAY) as a: await refused(a,runs,run_id); await refused(a,runs,run_id,"reject")
    assert paid==[]
    async with on(v,runs,tmp_path,PAY) as a: d=await a.resume(run_id,"approve",reviewer="ada")
    assert d.status is RunStatus.SUCCESS and paid==[5],d
    paid.clear(); run_id=await paused_on(v,runs,tmp_path,"t2")
    async with on(other(v),runs,tmp_path,PAY) as a:
        assert (await a.resume(run_id,"cancel",reviewer="ada")).status is RunStatus.CANCELLED
    assert paid==[]
@pytest.mark.parametrize("v",V)
@pytest.mark.parametrize("way",["from","to"])
async def test_v_turns(runs,tmp_path,v,way):
    for o in ("function",other(v)):
        b,a_=(v,o) if way=="from" else (o,v)
        async with on(b,runs,tmp_path,[("look",{})]) as a:
            f=await a.run(ASKED,user="ada",thread=o); assert f.status is RunStatus.SUCCESS,f.error
        heard=[]
        async with on(a_,runs,tmp_path,[],heard=heard) as a: s=await a.run("And now?",user="ada",thread=o)
        assert s.status is RunStatus.SUCCESS,s.error
        assert ASKED in said(heard) and "140 units" in said(heard)
@pytest.mark.usefixtures("writes_unasked")
@pytest.mark.parametrize("v",V)
async def test_v_crash(runs,tmp_path,v):
    run_id=await crashed_on(v,runs,tmp_path)
    async with on(other(v),runs,tmp_path,[("book",{"amount":5})]) as a:
        await a.harness.worker([a]).run_once()
    e=await record_of(runs,run_id); assert e.error.code=="ENGINE_CHANGED" and paid==[5]
