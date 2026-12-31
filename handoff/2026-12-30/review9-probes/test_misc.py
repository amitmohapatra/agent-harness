from tests.integration.test_react_background_approval import *
from tests.integration import test_react_background_approval as B
from langgraph.checkpoint.memory import InMemorySaver
from tests.integration.test_react_background_approval import _final
from ebt import as_an_older_release, on, turn, said, missing, count, kept_by
from tests.support.planned import PlannedChat
for k in [k for k in globals() if k.startswith("test_")]: del globals()[k]
@pytest.mark.parametrize("first",["claude","kimi"])
async def test_task_follow_up_other_engine(servers,tmp_path,monkeypatch,first):
    turns,opened=first_held(tmp_path); home=tmp_path/"k"; home.mkdir()
    def target(n):
        c=(n==0)==(first=="claude")
        return claude_stand_in(tmp_path,turns if n==0 else HEARD) if c else kimi_stand_in(home,[*([{"held":str(opened)}] if n==0 else []),{"text":"FOUND-BY-KIMI"}])
    here,there=on_both(servers,target,with_task("update_async_task",message=SHORTER),"Sent.",with_task("update_async_task",message="shortest, please"),"Again.",monkeypatch=monkeypatch)
    task=await started_task(servers[0],here); opened.touch()
    await until(lambda:_final(servers[0],task.run_id))
    await followed_up(there,servers[1],task,"make it shorter",2)
    await followed_up(here,servers[0],task,"shorter still",3)
    k=recorded(home); P=[str(p) for p in k["prompts"]]; C=[s["context"]+str(s["prompt"])+str(s["earlier"]) for s in served(tmp_path)]
    seq=[C[0],P[0],C[1]] if first=="claude" else [P[0],C[0],P[1]]
    ans=["heard: lighthouses","FOUND-BY-KIMI"] if first=="claude" else ["FOUND-BY-KIMI","shorter, please"]
    print("TASK",first,"2nd has q/a:", "lighthouses" in seq[1], ans[0] in seq[1],"| 3rd has q1,q2,a1,a2:","lighthouses" in seq[2],SHORTER in seq[2],ans[0] in seq[2],ans[1] in seq[2])
async def test_checkpointer(tmp_path):
    from trellis import Harness, Settings
    from langchain.agents import create_agent
    from trellis.harness.runs import LocalRuns
    runs=LocalRuns(); saver=InMemorySaver(); given=[]
    for n,e in enumerate(["g","function","g"]):
        heard=[]
        if e=="g":
            async with Harness(config=Settings(),runs=runs) as h:
                m=PlannedChat([]); a=h.wrap(create_agent(m,[],checkpointer=saver),id="desk")
                r=await a.run(f"question {n}",user="ada",thread="t"); given.append(str([getattr(m,k,None) for k in ("seen","requests","calls","asked","prompts")])+str(m.__dict__))
        else:
            async with on(e,runs,tmp_path,[("count",{"n":77})],heard) as a: r=await turn(a,f"question {n}"); given.append(said(heard))
        print("CP",n,e,r.status,r.answer)
    print("CP3 has",{t:t in given[2] for t in("question 0","question 1","Done. 77 counted","77 counted")})
async def test_two_agents_and_ids(tmp_path):
    """another agent id on the same thread is not handed the session; same as main"""
    from trellis.harness.runs import LocalRuns
    runs=LocalRuns(); heard=[]
    async with on("claude_agent_sdk",runs,tmp_path,[]) as a: await turn(a,"q0")
    from trellis import Harness, Settings
    from tests.support.adapters import ARMS, options_of
    async with Harness(config=Settings(host_execution="allow"),runs=runs) as h:
        t,g=await ARMS["claude_agent_sdk"](h,[count],tmp_path,[],seen=heard)
        await h.wrap(t,id="other").run("q1",user="ada",thread="t")
    x=json.loads(heard[0].read_text()); print("OTHER ID resume",x["resume"])
async def test_big_results(tmp_path):
    """Claude's large result handed on to Kimi"""
    from trellis.harness.runs import LocalRuns
    runs=LocalRuns(); 
    async with on("claude_agent_sdk",runs,tmp_path,[("count",{"n":5})]) as a: r=await turn(a,"q0")
    j=await kept_by(runs,r.run_id); print("KEPT KEYS",{k for k,v in j.dump().items() if v})

@pytest.mark.parametrize("older",[True,False])
async def test_same_kimi_server_after_old_session(tmp_path,monkeypatch,older):
    from trellis.harness.runs import LocalRuns
    from tests.support.memory import FakeMemoryService
    for mem in (None,FakeMemoryService()):
        runs=LocalRuns(); told=["What is the stock?","Done. 41 counted"]
        with monkeypatch.context() as p:
            if older: as_an_older_release(p)
            async with on("claude_agent_sdk",runs,tmp_path,[("count",{"n":41})],memory=mem) as a:
                await turn(a,told[0]); await a.harness.writes.drain()
        heard=[]
        async with on("kimi",runs,tmp_path,[],heard,memory=mem) as a:
            for q in("second","third","fourth"):
                await turn(a,q); await a.harness.writes.drain()
                print("SAMESERVER older",older,"mem",bool(mem),q,"lacks",missing(told,heard))
        heard=[]
        async with on("kimi",runs,tmp_path,[],heard,memory=mem) as a: await turn(a,"fifth"); print("  NEW SERVER fifth lacks",missing(told,heard))
