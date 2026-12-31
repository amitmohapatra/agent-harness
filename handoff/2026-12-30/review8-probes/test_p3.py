"""NO engine changed: a worker dies between a sub-agent's pause and its parent's; the rows a query reads."""
from test_p2 import *
from test_p1 import _reset
for n in list(globals()):
    if n.startswith("test_") and callable(globals()[n]): del globals()[n]
@pytest.mark.parametrize("cut",[1,2,3])
async def test_wrong_rows(runs,monkeypatch,cut):
    S=lambda n:("big",{"n":n})
    turns=[]
    for n in (1,2,3,4): turns+=[S(n),*([("pay",{"amount":5})] if n==cut else []),f"k{n}"]
    show("--- kid",cut,"of 4 paused as the worker died")
    async with Harness(config=Settings(),runs=runs) as h:
        kid=arm(h.wrap(ReAct("k",ScriptedChat(turns)),id="kid"),[big,pay])
        top=ScriptedChat([("lead",{"message":"go"})])
        async def lead(input: str, agent: Runtime) -> str:
            rs=[(await kid.run(str(n),user="ada")).answer for n in range(1,5)]
            named=agent.replay.journal.named; show("told",named)
            top.turns[:]=[("query_result",{"file_path":p,"sql":"SELECT v AS from_kid, count(*) AS rows FROM result GROUP BY v"}) for p in named]
            top.turns+=[("query_result",{"file_path":p,"sql":f"SELECT v AS from_kid, count(*) AS rows FROM {t} GROUP BY v"}) for p,t in named.items()]+["done"]
            return " ".join(map(str,rs))
        a=h.wrap(ReAct("top",top,subagents=[h.wrap(lead,id="lead")]),id="top")
        run_id=(await a.start("go",user="ada")).id
        await dying(runs,a,monkeypatch,1,ids=("top",)); show("open after the crash",await open_runs(runs))
        await a.harness.worker([a]).run_once()
        await a.resume(run_id,"approve",reviewer="ada")
        await a.harness.worker([a]).run_once()
        r=await record_of(runs,run_id); show(r.status,r.output,r.error,paid)
        for m in top.requests[-1]["messages"]:
            for c in m.get("tool_calls") or []: show("asks",c["function"]["arguments"])
            if m["role"]=="tool": show("told",str(m["content"])[:300].replace("\n"," ; "))
