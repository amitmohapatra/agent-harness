"""Model-free repro: what each framework arm of the asking suite offers and tells the model
about asking, and what a call of ask_user gets back. Scripted model; no paid call."""
import asyncio, json, sys
from tests.support.chat_model import ScriptedChatModel
from benchmark.cost import asking as A

def text(m):
    c = getattr(m, "content", m)
    if isinstance(c, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c)

async def one(adapter, case_id, script):
    case = next(c for c in [*A.cases(), *A.more()] if c.id == case_id)
    model = ScriptedChatModel(turns=list(script))
    row = await A.run_case(case, model, "repro", adapter=adapter, memory="off")
    first = model.seen[0] if model.seen else []
    told = [text(m) for m in first]
    tools = list(model.described[0].keys()) if model.described else []
    note = any("## Asking the user" in t for t in told)
    howto = any("One question (up to 4 related)" in t for t in told)
    out = {"adapter": adapter, "case": case_id, "tools_ask": [t for t in tools if t == "ask_user" or t.startswith("pick_")],
           "ask_user_desc": (model.described[0].get("ask_user") or "")[:200] if model.described else None,
           "note": note, "how_to_ask": howto, "via": row["via"], "passed": row["passed"], "problems": row["problems"],
           "status": row["status"], "asks_open": row["asks_open"]}
    # what came back to an ask_user call (the tool message after it)
    for msgs in model.seen[1:]:
        for m in msgs:
            if getattr(m, "type", "") == "tool" and getattr(m, "name", "") == "ask_user":
                out["ask_user_result"] = text(m)[:400]
    print(json.dumps(out))

ASK = ("ask_user", {"question": "Which delivery date?", "kind": "date"})
async def main():
    for adapter in ("react", "langgraph", "graph", "deepagents"):
        await one(adapter, "front-date", [ASK, "ok"])
        await one(adapter, "front-plain", [ASK, "Which delivery date do you want?"])
asyncio.run(main())
