"""First replies (by time) of a Claude process's CLI session files: cache read / written tokens."""
import os
import glob, json, sys
A = os.environ["A2A_HOME"]
rows = []
for f in glob.glob(f"{A}/run/{sys.argv[1]}/xdg-data/trellis/claude/**/*.jsonl", recursive=True):
    for l in open(f):
        try: x = json.loads(l)
        except Exception: continue
        u = (x.get("message") or {}).get("usage") if x.get("type") == "assistant" else None
        if u: rows.append((x.get("timestamp"), u.get("cache_read_input_tokens"), u.get("cache_creation_input_tokens")))
rows.sort()
print(sys.argv[1], "first replies (time, cache_read, cache_written):", rows[:3])
