import json, os, pickle, random
from pathlib import Path
import pytest
from chat import *
from tests.support.memory import FakeMemoryService
A,B=map(int,os.environ.get("SEEDS","0:4").split(":")); D=os.environ.get("CHATOUT"); R=os.environ.get("ROLL")
@pytest.mark.timeout(300)
@pytest.mark.skipif(not D,reason="")
@pytest.mark.parametrize("seed",range(A,B))
@pytest.mark.parametrize("shape",["turns","child"])
async def test_chat(shape,seed,tmp_path,monkeypatch):
    rnd=random.Random(f"{shape}{seed}"); reset(); install(monkeypatch); runs=LocalRuns(); mem=FakeMemoryService() if seed%3==2 else None
    meta=dict(n=0,out=[],bg=[],left=[],ses={}); servers=[]
    try:
        for _ in range(7): await step(runs,tmp_path,meta,rnd,shape,mem,servers)
    finally:
        for _,h,_,_ in servers:
            with contextlib.suppress(BaseException): await h.__aexit__(None,None,None)
    fin=await finals(runs)
    Path(D).mkdir(parents=True,exist_ok=True)
    x={"out":meta["out"],"fx":st.fx,"calls":st.calls,"runs":fin,"journals":st.dumps}
    (Path(D)/f"{shape}-{seed}.json").write_text(json.dumps(x,default=str).replace(str(tmp_path),"TMP").replace(os.environ["TREE"],"TREE"))
OWN={"_payloads","_payload_root","_lock","artifacts","schedules","path","_depth"}
@pytest.mark.skipif(not R,reason="")
@pytest.mark.parametrize("seed",range(A,B))
async def test_roll(seed,monkeypatch):
    d=Path(R)/str(seed); (d/"w").mkdir(parents=True,exist_ok=True); (d/"pl").mkdir(exist_ok=True); f=d/"m.json"
    meta=json.loads(f.read_text()) if f.exists() else dict(n=0,out=[],bg=[],left=[],ses={},fx=[])
    rnd=random.Random(f"{seed}.{meta['n']}"); reset(); st.live=False; st.fx=[tuple(x) for x in meta["fx"]]
    runs=LocalRuns(payload_root=d/"pl")
    if (d/"s.pkl").exists(): vars(runs).update(pickle.loads((d/"s.pkl").read_bytes()))
    meta["bg"]=[]
    await step(runs,d/"w",meta,rnd,"rolled"); meta["fx"]=st.fx; f.write_text(json.dumps(meta,default=str))
    (d/"s.pkl").write_bytes(pickle.dumps({k:v for k,v in vars(runs).items() if k not in OWN}))
    (d/f"fin{meta['n']}.json").write_text(json.dumps(await finals(runs),default=str))
