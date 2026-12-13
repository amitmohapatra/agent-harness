"""skill_tables through the two CLI arms, free: real Kimi 2.8.1 on the scripted local endpoint,
and the repo's fake Claude CLI (never the real one). usage: cli_tables.py <kimi|claude> <dir>"""
import asyncio, dataclasses, json, os, sys
from pathlib import Path
from benchmark.cost import complex as cx, freeconv, run as runner, tables
from trellis import Settings

arm, work = sys.argv[1], Path(sys.argv[2])
runner.Settings.from_env = classmethod(lambda cls: Settings())
os.environ["KIMI_RUN_ROOT"] = str(work / "kimi"); os.environ["CLAUDE_RUN_ROOT"] = str(work / "claude")
CASES = {c.id: c for c in cx.cases() if c.category == "skill_tables"}
sq = lambda s: "".join(str(s).split())

def read_first(case, call):
    first = dataclasses.replace(case.turns[0], calls=(((call),), *case.turns[0].calls))
    return dataclasses.replace(case, turns=(first, *case.turns[1:]))

async def one(case):
    adapt = None
    model = cx.scripted_model(case, keyed=True)
    if arm == "claude":
        keyed = work / f"{case.id}.keyed.json"
        script = [(t.text, [*(list(r) for r in t.calls), cx.said(t)]) for t in case.turns]
        keyed.write_text(json.dumps(freeconv.claude_script(script)))
        adapt = freeconv.fake_claude(keyed, work / f"sessions-{case.id}",
                                     {"FAKE_CLAUDE_READS": str(work / f"reads-{case.id}.jsonl")})
    h = runner.harness()
    try:
        row, requests = await cx.run_case(h, case, model=model, history="thread", window=None,
            max_steps=60, run_seconds=300, spend=cx.Spend(None, None), tag="cli", adapter=arm,
            variant="main", adapt=adapt)
    finally:
        await h.aclose()
        await cx.scripted_detached()
    seen = []
    if arm == "claude":  # what the fake CLI's "model" was given, read as the scorer reads a request
        record = json.loads((work / f"sessions-{case.id}" / "record.json").read_text())
        offered = [*(record.get("allowed_tools") or []), *(record.get("tools") or [])]
        offered = [x if isinstance(x, str) else x.get("name", "") for x in offered]
        reads = [json.loads(x) for x in (work / f"reads-{case.id}.jsonl").read_text().splitlines() if x.strip()]
        skill_files = json.dumps(record.get("plugins"))
        seen = [{"messages": [{"role": "tool", "content": r.get("read") or ""} for r in reads]
                 + [{"role": "tool", "content": t} for d in (record.get("plugins") or {}).values()
                    for n, t in d.items() if n.endswith("SKILL.md")],
                 "tools": offered, "reply": None}]
    for t, turn in zip(row["turns"], case.turns):
        hs = (t.get("score") or {}).get("harness") or {}
        if seen:
            seen[0]["reply"] = cx.said(turn)  # the fake model's last reply: its script's
            hs = tables.harness_side(turn.expect.value, t, seen) if turn.expect is not None and hasattr(turn.expect.value, "skill") else hs
        same = sq(t.get("answer")) == sq(cx.said(turn))
        print(json.dumps({"case": case.id, "turn": t["turn"], "status": t["status"],
              "correct": (t.get("score") or {}).get("correct"), "answer_is_scripts": same,
              **{k: hs.get(k) for k in ("skill_read", "skill_delivered", "results", "reply_unaltered", "tool_calls", "least_calls")}}))
    if os.environ.get("DUMP") == case.id:
        t = row["turns"][0]; want = case.turns[0].expect.value
        print("native:", t.get("native"), "calls[0]:", (t.get("calls") or [None])[0])
        texts = [cx._texts(m) for q in requests for m in q.get("messages") or () if cx._role(m) == "tool"]
        print("tool results:", len(texts), "skill whole in one:", any(sq(want.skill_text) in sq(x) for x in texts))
        print("first results:", [x[:160] for x in texts[:2]])
        for q in requests:
            for m in q.get("messages") or ():
                if sq(want.skill_text) in sq(cx._texts(m)):
                    print("skill whole in a", cx._role(m), "message:", cx._texts(m)[:200].replace("\n", " ")); break
            else:
                continue
            break
        else:
            body = sq(want.skill_text)
            best = max((cx._texts(m) for q in requests for m in q.get("messages") or ()), key=lambda x: len(os.path.commonprefix([sq(x)[sq(x).find(body[:40]):], body])) if body[:40] in sq(x) else 0)
            print("skill not whole anywhere; nearest has its start:", body[:40] in sq(best))
    return row

async def main():
    name = lambda c: c.skills[0][0]
    for cid in os.environ.get("ONLY", "tables-02,tables-05,tables-06").split(","):
        case = CASES[cid]
        if cid == "tables-02":
            case = read_first(case, ("Skill", {"skill": name(case)}))
        await one(case)

asyncio.run(main())
