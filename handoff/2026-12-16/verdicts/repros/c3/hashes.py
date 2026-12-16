import json,glob,re,hashlib,os
EX="/home/user/a2a-scratch/capture/extract"
R=[json.loads(l) for l in open("runs.jsonl") if '"asking' in l]
def norm(s):
    s=re.sub(r"\d{4}-\d{2}-\d{2}[T ,][^\s)]*","<T>",s); s=re.sub(r"\d{2}:\d{2}-\d{2}:\d{2}","<H>",s)
    s=re.sub(r"rep\d","repN",s); s=re.sub(r"u_[0-9a-f]{32}","u_X",s); s=re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}","<id>",s)
    s=re.sub(r"<total_tokens>\d+","<tt>",s); s=re.sub(r"\d{2}:\d{2}","<hm>",s); s=re.sub(r"Today's date is [^\n]*","",s)
    return s
h=lambda s: hashlib.sha1(norm(s).encode()).hexdigest()[:8]
for r in R:
    f=os.path.join(EX,r["file"])
    L=[json.loads(l) for l in open(f)]
    if r["cli"]=="claude":
        shape=next(d["shape"] for d in L if d.get("type")=="api-request-shape")
        sysh=h(json.dumps(shape["system"])); tools=h(json.dumps(sorted(shape["tools"],key=lambda t:t["name"])))
        blob=next(b for b in L if b.get("type")=="api-request-blob" and "UserPromptSubmit hook additional context" in json.dumps(b))
        ctx=h(blob["message"]["content"][0]["text"])
    else:
        sysh=h(next(d["systemPrompt"] for d in L if d.get("type")=="profile.bind"))
        snap=next(d for d in L if d.get("type")=="llm.tools_snapshot")
        tools=h(json.dumps(sorted(snap["tools"],key=lambda t:t["name"])))
        tp=next(d for d in L if d.get("type")=="turn.prompt")
        ctx=h(json.dumps(tp["input"]))
    mode="auto" if "auto" in r["cell"] else "decl"
    pre = next((i for i,s in enumerate(r["steps"]) if s[0] in ("text","assistant-text")),99) < next((i for i,s in enumerate(r["steps"]) if s[0]=="call"),99)
    print(f"{r['cli']:6} {mode} {r['case']:12} {r['cell'][-4:]} pass={str(r['passed']):5} via={str(r['via']):8} sys={sysh} tools={tools} ctx={ctx} text_first={pre}")
