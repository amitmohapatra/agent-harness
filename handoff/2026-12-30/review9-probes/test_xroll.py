"""One turn a process: ENGINE env; prints which earlier turns the turn lacks."""
import os, json, pickle
from pathlib import Path
import pytest
from rdiff import LocalRuns
from ebt import on, said, count
OWN={"_payloads","_payload_root","_lock","artifacts","schedules","path","_depth"}
R=os.environ.get("ROLL")
@pytest.mark.skipif(not R,reason="")
async def test_x(tmp_path):
    d=Path(R); (d/"pl").mkdir(parents=True,exist_ok=True); f=d/"m.json"; told=json.loads(f.read_text()) if f.exists() else []
    n=len(told)//2; runs=LocalRuns(payload_root=d/"pl")
    if (d/"s.pkl").exists(): vars(runs).update(pickle.loads((d/"s.pkl").read_bytes()))
    heard=[]; e=os.environ["ENGINE"]
    async with on(e,runs,tmp_path,[("count",{"n":100+n})],heard) as a:
        r=await a.run(f"question {n}",user="ada",thread="t")
    if e=="claude_agent_sdk":
        x=json.loads(heard[0].read_text()); g=x["context"]+str(x["prompt"])+str(x["earlier"])+(("" .join(told)) if x["resume"] else "")
        extra="resumed" if x["resume"] else "new"
    else: g=said(heard); extra=""
    print("X:",os.environ["TREE"][-4:],e,extra,str(r.status),"lacks",[t for t in told if t not in g])
    f.write_text(json.dumps(told+[f"question {n}",str(r.answer).splitlines()[-1]]))
    (d/"s.pkl").write_bytes(pickle.dumps({k:v for k,v in vars(runs).items() if k not in OWN}))
