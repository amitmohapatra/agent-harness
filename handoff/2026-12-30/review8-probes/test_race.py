import collections, os
from rdiff import scenario
import pytest
N=int(os.environ.get("N","60"))
C=collections.Counter()
@pytest.mark.parametrize("i",range(N))
@pytest.mark.parametrize("seed",[1005,1024,1031])
async def test_x(i,seed,tmp_path,monkeypatch):
    d,_=await scenario("par-children",seed,tmp_path,monkeypatch)
    C[seed, tuple(str(o[1])+":"+str(o[3])[:40]*(o[3]!="None") for o in d["out"] if o[0]=="end"), len(d["fx"])]+=1
def test_z():
    for k,v in sorted(C.items(),key=str): print("P:",v,k)
