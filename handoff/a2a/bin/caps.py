"""Round-2 caps from round 1's measured spend and the scripted call counts (scratch, not committed)."""

import math

ARMS = ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude", "kimi", "openai-sandbox"]
# measured round-1 complex spend (ledger)
A = dict(react=.1349, **{"react-deep": .1546}, langgraph=.1381, graph=.3450, deepagents=.1528, openai=.3675, claude=.2237, kimi=.1849)
B = dict(react=.0412, **{"react-deep": .0625}, langgraph=.0403, graph=.1451, deepagents=.0628, openai=.1332, claude=.0894, kimi=.0787)
# scripted model calls per group (smoke at c40d11d7 / 137e9ba1); claude: react's (no scripted claude)
CALLS = {
    "react": dict(A=219, C=306, D=259, E=185, nhl=25, hitlend=2, tables=36),
    "react-deep": dict(A=219, C=306, D=259, E=187, nhl=37, hitlend=2, tables=36),
    "langgraph": dict(A=219, C=301, D=259, E=185, nhl=35, hitlend=3, tables=36),
    "graph": dict(A=186, C=300, D=178, E=150, nhl=33, hitlend=3, tables=35),
    "deepagents": dict(A=219, C=358, D=259, E=185, nhl=43, hitlend=3, tables=36),
    "openai": dict(A=186, C=288, D=178, E=150, nhl=36, hitlend=4, tables=35),
    "kimi": dict(A=180, C=289, D=178, E=160, nhl=34, hitlend=2, tables=35),
}
CALLS["claude"] = CALLS["react"]
CALLS["openai-sandbox"] = CALLS["openai"]
A["openai-sandbox"], B["openai-sandbox"] = A["openai"], B["openai"]
# context per call against batch A's (C: long adversarial results; E and tables: long workflows)
CTX = dict(C=1.5, D=1.0, E=3.0, nhl=1.0, hitlend=1.0, tables=3.0)
MARGIN = 2.0
# the biggest unmeasured groups at 1.5x, so caps and the reserve fit the room together
GM = {"C": 1.5, "E": 1.5, "tables": 1.5}
# the sandbox pass: the openai-sandbox arm runs only these complex categories
SBX = "cando,adv_files,adv_pipeline,skill_tables,native,layers"


def up(x: float, step: float = 0.05) -> float:
    return round(math.ceil(x / step - 1e-9) * step, 2)


caps: dict[str, dict[str, float]] = {}
for arm in ARMS:
    per_call = A[arm] / CALLS[arm]["A"]
    c = {"A": up(1.5 * A[arm]), "B": up(2.0 * B[arm])}
    for g in ("C", "D", "E", "nhl", "hitlend", "tables"):
        c[g] = max(0.05, up(GM.get(g, MARGIN) * per_call * CALLS[arm][g] * CTX[g]))
    caps[arm] = c
# the sandbox arm runs the code/files/skills categories only: about a third of A's and C's cases,
# all of native/layers and skill_tables, no hitl_end
sb = caps["openai-sandbox"]
caps["openai-sandbox"] = {"SBX": up(0.35 * sb["A"] + 0.25 * sb["C"] + sb["nhl"] + sb["tables"])}

# skills/schedules/asking: round 1's pilot cost a case x cases x 2.5
SKP = dict(react=.0023, **{"react-deep": .0031}, langgraph=.0037, graph=.0069, deepagents=.0033, openai=.0060, claude=.0043, kimi=.0067)
SCP = dict(react=.0025, **{"react-deep": .0040}, langgraph=.0024, graph=.0066, deepagents=.0038, openai=.0060, claude=.0070, kimi=.0091)
suites = {}
for arm in ARMS[:-1]:
    suites[arm] = {
        "skills": up(2.0 * SKP[arm] / 2 * 75),
        "schedules": up(2.0 * SCP[arm] / 3 * 134),
        "asking": up(2.0 * SCP[arm] / 3 * 51),
    }
FREECONV = {"react,react-deep,deepagents,openai,openai-session": 2.50, "claude (PROXY_BASE)": 0.50, "kimi": 0.60}

cols = ["skills", "schedules", "asking", "A", "B", "C", "D", "E", "nhl", "hitlend", "tables", "SBX"]
print(f"{'arm':15}" + "".join(f"{c:>9}" for c in cols) + f"{'sum':>9}")
total = 0.0
colsum = {c: 0.0 for c in cols}
for arm in ARMS:
    row = {**suites.get(arm, {}), **caps[arm]}
    s = sum(row.values())
    total += s
    for c in cols:
        colsum[c] += row.get(c, 0)
    print(f"{arm:15}" + "".join(f"{row.get(c, 0):9.2f}" if c in row else f"{'-':>9}" for c in cols) + f"{s:9.2f}")
print(f"{'sum':15}" + "".join(f"{colsum[c]:9.2f}" for c in cols) + f"{total:9.2f}")
fc = sum(FREECONV.values())
spent, limit = 2.6003, 48.0
room = limit - spent
caps_total = total + fc
print(f"freeconv {fc:.2f}; caps {caps_total:.2f}; room {room:.2f} = limit {limit} - spent {spent}")
# expected spend: round 1's measured where there is one (A, B), else the cap / MARGIN
exp = {c: colsum[c] / (1.5 if c in ("A", "C", "E", "tables") else 2.0) for c in cols}
cx_exp = sum(exp[c] for c in ("A", "B", "C", "D", "E", "nhl", "hitlend", "tables", "SBX"))
all_exp = sum(exp.values()) + fc / 2
# three repeats: the turns that fail run again three times. Round 1 (cxA, cxB): 80 of 1290 turns
# failed (6.2%); C and E are harder, so 12% is assumed for the round
repeats3 = 3 * 0.12 * cx_exp
prov = 0.15 * cx_exp
print(f"expected spend: complex {cx_exp:.2f}, all suites {all_exp:.2f}")
print(f"reserve: three repeats of the failed turns (3 x 12% of complex) {repeats3:.2f} + provider reruns (15%) {prov:.2f} = {repeats3 + prov:.2f}")
print(f"expected + reserve {all_exp + repeats3 + prov:.2f} vs room {room:.2f}; caps (worst case, every process to its cap) {caps_total:.2f}; caps + reserve {caps_total + repeats3 + prov:.2f}")
