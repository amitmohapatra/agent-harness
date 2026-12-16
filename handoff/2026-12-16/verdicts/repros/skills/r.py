import asyncio, json, sys
import anthropic.resources.messages as m
from langchain_anthropic import ChatAnthropic
from trellis import Harness, ReAct, sandbox
seen=[]
async def create(self, **kw):
    seen.append(kw.get("system"))
    raise RuntimeError("stop")
m.AsyncMessages.create = create
async def main(backend):
    h = Harness()
    model = ChatAnthropic(model="claude-haiku-5-5", api_key="x", max_retries=0)
    kw = {"backend": sandbox()} if backend else {"tools": [sandbox()]}
    agent = h.wrap(ReAct("You are a helper.", model, **kw), id="r"+str(backend))
    r = await agent.run("hi", user="u")
    print(backend, r.status, str(r.error)[:120])
    for s in seen[-1:]:
        if isinstance(s, list):
            print([(len(b.get("text","")), b.get("cache_control"), b.get("text","")[:50]) for b in s])
        else: print(type(s), len(s or ""))
for b in (True,): asyncio.run(main(b))
