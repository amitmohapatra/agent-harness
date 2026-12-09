"""Free: list cases per suite from the code (no network: sockets refused)."""
import json, socket, sys, collections
def _no(*a, **k): raise RuntimeError("network refused")
socket.socket.connect = _no; socket.create_connection = _no
from benchmark.cost import complex as cx, skills, schedules, asking, variants
out = {}
sc = schedules.cases()
out["schedules_memory"] = [c.id for c in sc if c.memory]
out["schedules_off_ids"] = [c.id for c in sc if not c.memory]
out["schedules_fields"] = sorted(vars(sc[0]).keys()) if hasattr(sc[0], "__dict__") else str(type(sc[0]))
sk = skills.cases()
out["skills_script"] = [(c.id, c.category, len(c.turns)) for c in sk if c.id in ("follow-script", "tools-script")]
ak = asking.cases()
out["asking_with_memory_text"] = sum(1 for c in ak if c.memory)
out["asking_total"] = len(ak)
every = cx.cases()
cats = collections.OrderedDict()
for c in every:
    cats.setdefault(c.category, []).append((c.id, len(c.turns), list(c.adapters) if c.adapters else None, bool(c.scripted), bool(c.coding)))
out["complex_cats"] = {k: {"cases": len(v), "turns": sum(x[1] for x in v), "single": [x[0] for x in v if x[1]==1 and not x[2] and not x[3] and not x[4]]} for k, v in cats.items()}
print(json.dumps(out, indent=1, default=str))
