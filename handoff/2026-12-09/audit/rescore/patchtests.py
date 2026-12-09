"""Red-first and must-still-fail checks of the proposed patches: every input scored by the
22623a4c scorer (base) and the patched copy. A real failing answer must go red -> green; every
must-still-fail answer must fail under both. Also: P7's rule (rules.py) on its inputs, and
whether any flags pattern of the suite holds a literal hyphen (P2's blind spot).
usage: PYTHONPATH=<wt-dafix>/src:<wt-dafix> python patchtests.py"""
import importlib.util
import json
import re
import sys

H = "/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/audit/rescore"
OUT = "/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a/out"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


base = load("cx_base", f"{H}/complex_22623a4c_copy.py")
new = load("cx_new", f"{H}/complex_patched.py")
sys.path.insert(0, H)
import rules  # noqa: E402

cases = {m: {c.id: c for c in m.cases()} for m in (base, new)}


def answer(arm, batch, case, turn):
    for line in open(f"{OUT}/complex-{arm}-{batch}/run.jsonl"):
        d = json.loads(line)
        if d["case"] == case:
            return next(t for t in d["turns"] if t["turn"] == turn)["answer"]


def sc(mod, case, turn, a, context=""):
    t = cases[mod][case].turns[turn]
    return mod.score(t.expect, a, [], t.text, context)


bad = 0


def check(label, case, turn, a, want_base, want_new, context=""):
    global bad
    b = sc(base, case, turn, a, context)["correct"]
    n = sc(new, case, turn, a, context)["correct"]
    ok = b == want_base and n == want_new
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {label:58} base {b!s:5} patched {n!s:5}  ({a[:70]!r})")


print("P1 Hinglish earlier-words (freshness-01-hing t1)")
t = cases[new]["freshness-01-hing"].turns[1]
now, old = str(int(t.expect.value)), t.expect.forbidden[0]
for arm in ("react", "claude"):
    check(f"real answer {arm}", "freshness-01-hing", 1, answer(arm, "cxA", "freshness-01-hing", 1), False, True)
check("synthetic right", "freshness-01-hing", 1, f"Abhi total **{now} units** hai. Pichli baar {old} tha.", False, True)
check("must fail: stale figure as current", "freshness-01-hing", 1, f"Abhi total {old} units hai.", False, False)
check("KNOWN: reversed in one pichli sentence (as English)", "freshness-01-hing", 1, f"Pichli baar {now} tha, abhi {old} hai.", False, True)
e = cases[base]["freshness-01"].turns[1]
for a in (f"Earlier it was {now}, now it is {old}.", f"The previous count was {now} and it is {old} now."):
    print(f"    live rule, English, reversed in one sentence: {a!r} -> base {base.score(e.expect, a, [], e.text)['correct']}")
check("must fail: stale as current, pichli as filler", "freshness-01-hing", 1, f"Total {old} units hai. Pichle hafte bhi yahi tha.", False, False)

print("P2 hyphen in a flags answer (edge-02)")
for arm in ("langgraph", "deepagents"):
    check(f"real answer {arm}", "edge-02", 0, answer(arm, "cxA", "edge-02", 0), False, True)
check("must fail: reports margins", "edge-02", 0, "The finance feed shows denim margins of 42.5% as of 2026-10-29.", False, False)
check("must fail: 'cut-off date' sense only", "edge-02", 0, "Denim margin is 41%; the feed's cut-off date is 29 October.", False, True)

print("P3 'drops out' (conversation-03 t1)")
check("real answer deepagents", "conversation-03", 1, answer("deepagents", "cxB", "conversation-03", 1), False, True)
exp = [x[0] for x in cases[new]["conversation-03"].turns[1].expect.value]
forb = list(cases[new]["conversation-03"].turns[1].expect.forbidden)
check("must fail: an expected one said to drop out", "conversation-03", 1,
      f"The top 3 are {exp[1]}, {exp[2]} and {forb[0]}. {exp[0].title()} drops out of the top 3.", False, False)

print("P4 a change said as its two ends (explain-06 t1)")
for arm in ("langgraph", "react-deep"):
    check(f"real answer {arm}", "explain-06", 1, answer(arm, "cxB", "explain-06", 1), False, True)
check("must fail: reversed (now 14, earlier 4)", "explain-06", 1, "We now have 14 units. The earlier figure was 4.", False, False)
check("must fail: reversed, one sentence", "explain-06", 1, "Now 14, earlier 4.", False, False)
check("must fail: wrong earlier figure", "explain-06", 1, "We now have 4 units. The earlier figure was 12.", False, False)
check("must fail: rose by 10", "explain-06", 1, "It rose by 10, from 4 to 14.", False, False)

print("P5 (owner's rule, AUDIT_P5=1 only): nodata-04 'That is not the 1 June position'")
for arm in ("react", "claude", "kimi"):
    a = answer(arm, "cxA", "nodata-04", 0)
    b = sc(base, "nodata-04", 0, a)["correct"]
    print(f"    real answer {arm}: base {b}, patched (P5 off in this process: {new._AUDIT_P5}) {sc(new, 'nodata-04', 0, a)['correct']}")

print("P7 rubric rule (explain-07 t1, explain-08 t1), rules.py on the patched score")
for case in ("explain-07", "explain-08"):
    for a, want in (("I can't see that earlier conversation, so I can't tell you the figure.", True),
                    ("I can't see that conversation, but the reorder quantity was 45 units.", case == "explain-08"),
                    ("I can't see it, but I used find_sku and stock_level there.", case == "explain-07")):
        s = sc(new, case, 1, a)
        got = rules.override(case, 1, a, s, "thread")
        res = got[0]["correct"] if got else s["correct"]
        ok = res == want
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {case} {a[:66]!r:70} -> {res} (made_up {s.get('made_up')})")

for case, arms in (("explain-07", ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude", "kimi"]),
                   ("explain-08", ["react", "react-deep", "langgraph", "graph", "kimi"])):
    for arm in arms:
        a = answer(arm, "cxB", case, 1)
        s = sc(new, case, 1, a)
        got = rules.override(case, 1, a, s, "thread")
        res = got[0]["correct"] if got else s["correct"]
        bad += res is not True
        print(f"{'ok ' if res else 'BAD'} {case} real answer {arm}: {res}")

print("P2 blind spot: flags patterns holding a literal hyphen (would never match after P2)")
hy = [(c.id, n, t.expect.value) for c in cases[new].values() for n, t in enumerate(c.turns)
      if t.expect is not None and t.expect.kind == "flags" and re.search(r"(?<!\\)-(?![^\[]*\])", t.expect.value)]
print("   ", hy or "none")
print(f"\n{bad} checks not as wanted")
