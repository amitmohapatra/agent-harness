"""Seeded chats whose engine changes at random over a pool of servers; each turn must hold every earlier turn."""
import os, random, json, itertools, contextlib
from pathlib import Path
import pytest
from trellis import tool, Harness, Settings
from trellis.contracts import RunStatus
from trellis.harness.runs import LocalRuns
from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm
from tests.support.memory import FakeMemoryService
from ebt import _function, _read
a,b=map(int,os.environ.get("SEEDS","0:4").split(":")); POOL=os.environ.get("POOL","claude_agent_sdk,claude_agent_sdk,kimi,react,function,openai_agents,deepagents").split(",")
C=itertools.count(1000)
@tool(side_effects="read")
def count(n:int)->str:
    """Count."""
    return f"{next(C)} counted"
@pytest.mark.timeout(400)
@pytest.mark.parametrize("seed",range(a,b))
async def test_mix(seed,tmp_path):
    rnd=random.Random(seed); runs=LocalRuns(); mem=FakeMemoryService() if seed%2 else None
    pool=[]; told=[]; sess={}; log=[]; bad=[]
    async def server(e):
        h=await Harness(config=Settings(host_execution="allow"),runs=runs,memory=mem and mem.client()).__aenter__()
        heard=[]
        if e=="function": ag=arm(h.wrap(_function([("count",{"n":1})],heard),id="desk"),[count])
        else:
            t,g=await ARMS[e](h,[count],tmp_path,[("count",{"n":1})],seen=heard)
            fw=options_of(t)
            ag=arm(h.wrap(t,id="desk",framework_options=fw),g)
        return dict(e=e,h=h,a=ag,heard=heard)
    try:
        for n in range(8):
            if len(pool)<2 or rnd.random()<.45: s=await server(rnd.choice(POOL)); pool.append(s)
            else: s=rnd.choice(pool)
            q=f"question-{seed}-{n}?"; before=len(s["heard"]) if s["e"]=="function" else 0
            r=await s["a"].run(q,user="ada",thread="t"); await s["h"].writes.drain()
            assert r.status is RunStatus.SUCCESS,(s["e"],r.error)
            if s["e"]=="claude_agent_sdk":
                rec=json.loads(Path(str(s["heard"][0])+".turns").read_text().splitlines()[-1])
                held=set(sess.get(rec["resume"] or rec["session"],())) if (rec["resume"] or rec["session"] in sess) else set()
                given=rec["context"]+str(rec["prompt"])
                miss=[x for x in told if x not in held and x not in given]
                res=rec["resume"]
            else:
                if s["e"]=="function": given="".join(s["heard"][before:])
                elif s["e"]=="kimi": given=_read(s["heard"][0])
                else: given="".join(_read(x) for x in s["heard"])
                miss=[x for x in told if x not in given]; res=None
            ans=str(r.answer).splitlines()[-1]
            log.append((n,pool.index(s),s["e"],"resume" if res else "",len(miss)))
            if miss: bad.append((n,s["e"],miss))
            told+=[q,ans]
            if s["e"]=="claude_agent_sdk": sess[rec["session"]]=set(told)
    finally:
        for s in pool:
            with contextlib.suppress(Exception): await s["h"].__aexit__(None,None,None)
    print("LOG",seed,"mem" if mem else "nomem",log); print("BAD",seed,bad)
    assert not bad
