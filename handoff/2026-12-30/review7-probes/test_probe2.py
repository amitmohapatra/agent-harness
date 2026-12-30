from test_probe import *
from test_probe import _r, _read
@tool(side_effects="read")
def tag(n: str) -> str:
    """Tag it."""
    return f"result-{n}-end"
def txt(heard): return "".join(x if isinstance(x,str) else _read(x) for x in heard)
def deliver(h,e,plan,heard): return fn(plan,heard)
@pytest.mark.parametrize("after",["kimi","react","openai_agents","function"])
async def test_claude_from_base_answer(after,tmp_path,monkeypatch):
    runs=LocalRuns(); whole=Journal.dump
    async def on(e,q,plan,heard):
        async with H(runs) as h:
            tg,g=(fn(plan,heard),[tag]) if e=="function" else await ARMS[e](h,[tag],tmp_path,plan,seen=heard)
            return await arm(h.wrap(tg,id="desk"),g).run(q,user="ada",thread="t")
    with monkeypatch.context() as m:
        m.setattr(Journal,"dump",lambda j:{k:v for k,v in whole(j).items() if k!="engine"})
        r=await on("claude_agent_sdk","the first question",[("tag",{"n":"one"})],[]); print("\nfirst",r.status,r.answer)
    for q in("second","third"):
        heard=[]; r=await on(after,q,[],heard); print("CLAUDE(base)->",after,q,r.status,"sees first ANSWER:", "result-one-end" in txt(heard), "| question:", "the first question" in txt(heard))
@pytest.mark.parametrize("seed",range(20))
async def test_chat_answers(seed,tmp_path):
    rnd=random.Random(1000+seed); runs=LocalRuns(); want=[]; bad=[]; order=[]
    E=["function","react","openai_agents","claude_agent_sdk","kimi","deepagents","openai-sandbox","middleware","graph"]
    async with contextlib.AsyncExitStack() as stack:
        live={}
        for i in range(9):
            e=rnd.choice(E); keep=rnd.random()<.5; how=rnd.choice(["ok","ok","ok","approve","reject"]); order.append((e,how,keep)); heard=[]
            plan=[("tag",{"n":f"{i}"})]; plan=plan if how=="ok" else [("pay",{"amount":i}),*plan]
            h=await stack.enter_async_context(H(runs)) if keep else H(runs)
            if not keep: await h.__aenter__()
            tg,g=(fn(plan,heard),[pay,tag]) if e=="function" else await ARMS[e](h,[pay,tag],tmp_path,plan,seen=heard)
            a=arm(h.wrap(tg,id="desk",framework_options=options_of(tg)),g)
            r=await a.run(f"question-{i}-",user="ada",thread="t"); s=txt(heard)
            miss=[w for w in want if w not in s]
            if miss: bad.append((i,e,miss))
            if how!="ok": r=await a.resume(r.run_id,how,reviewer="ada")
            if r.status is not RunStatus.SUCCESS: bad.append((i,e,how,str(r.status),r.error))
            want+= [f"question-{i}-",f"result-{i}-end"]
            if not keep: await h.__aexit__(None,None,None)
    print("\nCHAT",seed,"BAD" if bad else "ok",bad,order if bad else "")
@pytest.mark.parametrize("mode",["session"])
async def test_own_session_answers(mode,tmp_path):
    runs=LocalRuns(); want=[]
    for i,e in enumerate(["openai","function","openai"]):
        heard=[]; plan=[("tag",{"n":f"{i}"})]
        async with H(runs) as h:
            tg,g=(fn(plan,heard),[tag]) if e=="function" else await ARMS["openai_agents"](h,[tag],tmp_path,plan,seen=heard)
            a=arm(h.wrap(tg,id="desk"),g); o={} if e=="function" else {"framework_options":{"session":SQLiteSession("x",tmp_path/"x.db")}}
            r=await a.run(f"question-{i}-",user="ada",thread="t",**o)
        s=txt(heard); print("\nOWN",i,e,r.status,"missing",[w for w in want if w not in s],"| told 'your history above holds their steps':","holds their steps" in s); want+=[f"question-{i}-",f"result-{i}-end"]
