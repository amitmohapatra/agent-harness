import json, os
from pathlib import Path
import pytest
from rdiff import scenario
OUT=Path(os.environ["ENGDIFF_OUT"]); OUT.mkdir(parents=True,exist_ok=True)
a,b=map(int,os.environ.get("SEEDS","0:5").split(":"))
@pytest.mark.parametrize("seed",range(a,b))
@pytest.mark.parametrize("engine",os.environ["ENGINES"].split(","))
async def test_r(engine,seed,tmp_path,monkeypatch):
    data,eng=await scenario(engine,seed,tmp_path,monkeypatch)
    s=json.dumps(data,default=str).replace(str(tmp_path),"TMP")
    (OUT/f"{engine}-{seed}.json").write_text(s); (OUT/f"{engine}-{seed}.engine").write_text(json.dumps(eng))
