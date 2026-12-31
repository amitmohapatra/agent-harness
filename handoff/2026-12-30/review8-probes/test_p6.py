from fam import *
from fam import _reset
@pytest.mark.parametrize("who",["asks","other"])
async def test_sib(runs,monkeypatch,who):
    async with beside(runs,other=pays(6)) as lead: run_id=await crashes(lead,runs,monkeypatch,after=2)
    async with beside(runs,**{"other":pays(6),who:react()}) as lead:
        await lead.harness.worker([lead]).run_once()
        r=await record_of(runs,run_id); print("P:",who,r.status,r.error and r.error.code)
        if r.status is RunStatus.PAUSED: await refused(lead,runs,run_id,who=who)
