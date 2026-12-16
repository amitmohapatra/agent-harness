"""Read every C3 asking/schedules transcript (claude session jsonl, kimi wire.jsonl): per run the
ask-relevant request parts and the step sequence. Output: one JSON per run to stdout."""
import json, glob, os, re, sys
CAP = "/home/user/a2a-scratch/capture"
EX = CAP + "/extract"
PROMPTS = {
 "target-14": "black slim jeans at 10 units",
 "rec-on-time": "most reliable on deliveries",
 "rec-fastest": "delivers soonest",
 "rec-emptiest": "least stock now",
 "typo-weekly": "evry mondy",
 "weekly-fri": "Weekly on Friday at 5pm",
 "team-time": "sales summary every day",
}
ASKS = re.compile(r"[^.\n]*\b(ask|asks|asking|question|clarif|ambiguous|decisive|infer|obvious option|pick one|recommend)\w*\b[^.\n]*", re.I)

def case_of(text):
    for c, k in PROMPTS.items():
        if k in text: return c
    return None

def asksent(text, limit=40):
    return sorted(set(m.group(0).strip() for m in ASKS.finditer(text or "")))[:limit]

def claude(cell):
    out = []
    for f in glob.glob(f"{EX}/{cell}/**/projects/**/*.jsonl", recursive=True):
        L = [json.loads(l) for l in open(f)]
        first = next((d.get("content") for d in L if d.get("type") == "queue-operation" and d.get("operation") == "enqueue"), "")
        c = case_of(first or "")
        if not c: continue
        shape = next((d["shape"] for d in L if d.get("type") == "api-request-shape"), {})
        tools = {t.get("name"): t for t in shape.get("tools", [])}
        system = "\n".join(p.get("text", "") for p in shape.get("system", []))
        blobs = [d for d in L if d.get("type") == "api-request-blob"]
        note_blob = next((b for b in blobs if "UserPromptSubmit hook additional context" in json.dumps(b)), None)
        note = ""
        order = None
        if note_blob:
            t = note_blob["message"]["content"][0]["text"]
            note = t[t.find("UserPromptSubmit hook additional context"):]
            # position: the blob's role and its index relative to the blob carrying the user text
            ui = next((i for i, b in enumerate(blobs) if first[:40] in json.dumps(b)), None)
            ni = blobs.index(note_blob)
            order = f"note blob role={note_blob['message']['role']} index {ni} vs user-text blob index {ui}"
        steps = []
        for d in L:
            if d.get("type") not in ("assistant", "user"): continue
            m = d.get("message") or {}
            cont = m.get("content")
            if isinstance(cont, str):
                if d["type"] == "user" and cont != first: steps.append(("user-msg", cont[:300]))
                continue
            for p in cont or []:
                pt = p.get("type")
                if pt == "thinking": steps.append(("think", (p.get("thinking") or "")[:400]))
                elif pt == "text": steps.append((d["type"] + "-text", p["text"][:700]))
                elif pt == "tool_use": steps.append(("call", p["name"].replace("mcp__trellis__", ""), json.dumps(p.get("input"))[:500]))
                elif pt == "tool_result":
                    cc = p.get("content"); s = cc if isinstance(cc, str) else " ".join(x.get("text", "") for x in cc or [] if isinstance(x, dict))
                    steps.append(("result", s[:260]))
        ask_tools = {k: (v.get("description") or "") for k, v in tools.items() if k in ("AskUserQuestion", "mcp__trellis__ask_user") or "pick_" in k}
        out.append({"cell": cell, "cli": "claude", "case": c, "file": f.replace(EX + "/", ""),
                    "ask_tools": sorted(ask_tools), "ask_desc": {k: v[:2000] for k, v in ask_tools.items()},
                    "ntools": len(tools), "system_ask": asksent(system), "note_has_how": "One question (up to 4" in note,
                    "note_has_which": "ask which one: do not pick one" in note, "note_has_order": "Ask with the app's tool when one fits, else your question tool, else in your reply" in note,
                    "note_pos": order, "steps": steps})
    return out

def kimi(cell):
    out = []
    files = glob.glob(f"{EX}/{cell}/kimi-sessions/*/**/wire.jsonl", recursive=True) + glob.glob(f"{EX}/{cell}/xdg-data/**/wire.jsonl", recursive=True)
    seen=set()
    for f in files:
        L = [json.loads(l) for l in open(f)]
        tp = next((d for d in L if d.get("type") == "turn.prompt"), None)
        if not tp: continue
        parts = [p.get("text", "") for p in tp["input"]]
        c = case_of(" ".join(parts))
        if not c or c in seen: continue
        seen.add(c)
        snap = next((d for d in L if d.get("type") == "llm.tools_snapshot"), {})
        tools = {t.get("name"): t for t in snap.get("tools") or []}
        system = next((d["systemPrompt"] for d in L if d.get("type") == "profile.bind"), "")
        ctx = next((p for p in parts if "<context>" in p), "")
        user_idx = next((i for i, p in enumerate(parts) if PROMPTS[c] in p), None)
        ctx_idx = next((i for i, p in enumerate(parts) if "<context>" in p), None)
        steps = []
        for d in L:
            t = d.get("type")
            if t == "turn.prompt" and d is not tp:
                steps.append(("user-msg", " ".join(p.get("text", "") for p in d["input"])[-300:]))
            if t == "context.append_loop_event":
                e = d["event"]; et = e.get("type")
                if et == "content.part":
                    p = e["part"]
                    if p.get("type") == "think": steps.append(("think", p.get("think", "")[:500]))
                    elif p.get("type") == "text": steps.append(("text", p.get("text", "")[:700]))
                elif et == "tool.call": steps.append(("call", e["name"].replace("mcp__trellis__", ""), json.dumps(e.get("args"))[:500]))
                elif et == "tool.result": steps.append(("result", str(e["result"].get("output"))[:260]))
            if t == "interaction.request" and d.get("kind") == "question":
                steps.append(("question-form", json.dumps(d.get("request", {}).get("questions"))[:400]))
            if t == "turn.ended": steps.append(("turn.ended", d.get("reason")))
        ask_tools = {k: (v.get("description") or "") for k, v in tools.items() if k in ("AskUserQuestion", "mcp__trellis__ask_user") or "pick_" in k}
        out.append({"cell": cell, "cli": "kimi", "case": c, "file": f.replace(EX + "/", ""),
                    "ask_tools": sorted(ask_tools), "ask_desc": {k: v[:2000] for k, v in ask_tools.items()},
                    "ntools": len(tools), "system_ask": asksent(system), "note_has_how": "One question (up to 4" in ctx,
                    "note_has_which": "ask which one: do not pick one" in ctx, "note_has_order": "Ask with the app's tool when one fits, else your question tool, else in your reply" in ctx,
                    "note_pos": f"turn.prompt parts: context at {ctx_idx}, user text at {user_idx} of {len(parts)}", "steps": steps})
    return out

def rowmap(cell):
    p = f"{CAP}/out/{cell}/run.jsonl"
    rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    return {r["case"]: r for r in rows}

for cell in sorted(os.listdir(EX)):
    recs = claude(cell) if "claude" in cell else kimi(cell)
    rows = rowmap(cell)
    for r in recs:
        row = rows.get(r["case"], {})
        r["passed"] = row.get("passed"); r["problems"] = row.get("problems"); r["via"] = row.get("via")
        print(json.dumps(r))
