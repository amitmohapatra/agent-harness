"""Dump a suite's case texts as JSON (id -> user messages), from the checkout on PYTHONPATH.
usage: casedump.py <suite>   (no network: sockets refused)"""
import json, socket, sys
def _no(*a, **k): raise RuntimeError("no network")
socket.socket.connect = _no; socket.create_connection = _no
suite = sys.argv[1]
mod = __import__(f"benchmark.cost.{suite}", fromlist=["cases"])
out = {}
for c in mod.cases():
    turns = list(getattr(c, "turns", ()) or ())
    texts = [getattr(t, "text", t) for t in turns]
    texts = [t if isinstance(t, str) else json.dumps(t, default=str) for t in texts]
    if suite == "asking":
        texts += [r if isinstance(r, str) else f"[reply] {r}" for r in (getattr(c, "replies", ()) or ())]
    out[c.id] = texts
json.dump(out, sys.stdout)
