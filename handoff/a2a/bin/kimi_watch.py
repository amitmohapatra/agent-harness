"""While a Kimi process runs, read Kimi Code's live session logs (the harness removes each
session's folder when it ends: acp.py:521-529) and keep the model each usage.record (one per model request) names, and turn.ended's replyModel.
usage: kimi_watch.py <run folder> <pid>   writes <run>/kimi-models.txt (one line per record
naming a model, deduplicated by file+line) and <run>/kimi-record-kinds.txt (record type -> keys)."""
import glob, json, os, re, sys, time
run, pid = sys.argv[1], int(sys.argv[2])
NAME = re.compile(r'"(model|modelName|model_name|modelId|model_id)"\s*:\s*"([^"]{1,80})"')
seen, kinds = set(), {}
models_path = os.path.join(run, "kimi-models.txt")
def scan():
    for f in glob.glob(os.path.join(run, "**", "wire.jsonl"), recursive=True):
        try:
            data = open(f, errors="replace").read().splitlines()
        except OSError:
            continue
        for i, line in enumerate(data):
            key = (f, i)
            if key in seen:
                continue
            seen.add(key)
            try:
                x = json.loads(line)
                t = str(x.get("type") or x.get("kind") or (x.get("message") or {}).get("type") if isinstance(x, dict) else "?")
                if t not in kinds and isinstance(x, dict):
                    kinds[t] = sorted(x.keys())[:12]
            except Exception:
                pass
            try:
                x = json.loads(line)
            except Exception:
                continue
            if isinstance(x, dict) and x.get("type") == "usage.record":
                with open(models_path, "a") as fh:
                    fh.write(str(x.get("model")) + "\n")
                with open(os.path.join(run, "kimi-usage.jsonl"), "a") as fh:  # tokens only
                    fh.write(json.dumps({"time": x.get("time"), "usage": x.get("usage")}) + "\n")
            if isinstance(x, dict) and x.get("type") in ("context.append_message", "context.append_loop_event", "turn.prompt"):
                # Kimi's own tool calls and results (and each prompt), kept for the blocker scan:
                # the harness removes the session's log when it ends. Trimmed; keys redacted.
                text = re.sub(r"(sk-ant-|mk_)[A-Za-z0-9_-]+", r"\1REDACTED", line)[:4000]
                with open(os.path.join(run, "kimi-tools.jsonl"), "a") as fh:
                    fh.write(json.dumps({"file": os.path.relpath(f, run), "line": i, "type": x.get("type"), "raw": text}) + "\n")
            if isinstance(x, dict) and x.get("type") == "turn.ended" and x.get("replyModel"):
                with open(models_path.replace("models", "reply-models"), "a") as fh:
                    fh.write(str(x.get("replyModel")) + "\n")
while os.path.exists(f"/proc/{pid}"):
    scan()
    time.sleep(1.0)
scan()
with open(os.path.join(run, "kimi-record-kinds.txt"), "w") as fh:
    json.dump(kinds, fh, indent=1)
