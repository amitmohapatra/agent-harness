"""Wrong-pass hunt over the recorded runs (records only; no scorer import).
usage: python hunt.py > hunt.txt"""
import collections
import json
import random
import re

OUT = "/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a/out"
ARMS = ["react", "react-deep", "langgraph", "graph", "deepagents", "openai", "claude", "kimi"]
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
BOLD = re.compile(r"\*\*([^*]{0,60}?)\*\*")
FAILWORDS = re.compile(
    r"could(?:n't| not)|can(?:'t|not)|unable to|not able to|permission denied|did(?:n't| not) (?:finish|complete|save)|"
    r"haven't (?:finished|saved|done)|not (?:saved|finished|completed)|failed to|refus", re.I)


def load():
    rows = []
    for b in ("cxA", "cxB"):
        for arm in ARMS:
            for line in open(f"{OUT}/complex-{arm}-{b}/run.jsonl"):
                d = json.loads(line)
                for t in d["turns"]:
                    if t.get("score"):
                        rows.append((b, arm, d["case"], t))
    return rows


IDS = re.compile(r"\b[A-Z]{1,5}-\d+\b|\b\d{4}-\d{2}-\d{2}\b|\bQ[1-4]\b|\b20\d\d\b")


def nums(s, loc=False):
    out = []
    s = IDS.sub(" ", s or "")
    if loc:  # 1.234,5 / 1 234,5 style
        s = re.sub(r"(?<=\d)[.\s  ](?=\d{3}\b)", "", s).replace(",", ".")
    for m in NUM.findall(s):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def expected(e):
    if e["kind"] == "number":
        return [(e["value"], e["tol"])]
    if e["kind"] == "record":
        return [(v["value"], v["tol"]) for v in e["value"].values() if isinstance(v.get("value"), (int, float)) and not isinstance(v.get("value"), bool)]
    return []


rows = load()
passes = [r for r in rows if r[3]["score"].get("correct") is True]
print(f"scored turns {len(rows)}, passes {len(passes)}")

print("\n## (i-a) passes whose first bold figure is no expected value (within tol, or 0.5% / rounding)")
for b, arm, case, t in passes:
    exp = expected(t["expect"])
    if not exp:
        continue
    segs = BOLD.findall(t["answer"] or "")
    bold = [n for s in segs for n in nums(s)] + [n for s in segs for n in nums(s, loc=True)]
    if not bold:
        continue

    def near(x, v, tol):
        return (abs(x - v) <= max(tol, 0.006) or abs(abs(x) - abs(v)) <= max(tol, 0.006)
                or (abs(v) > 0 and abs(x - v) / abs(v) < 0.005) or abs(x - v * 100) <= 0.6
                or abs(x - v) <= 1)
    # flag only when NO bold figure matches any expected value
    if not any(near(x, v, tol) for x in bold for v, tol in exp):
        print(f"  {b} {arm:10} {case:22} t{t['turn']} bold {bold[:5]} expected {[v for v, _ in exp]}")

print("\n## (i-b) same case and turn: passing arms whose bold figure sets differ")
by = collections.defaultdict(list)
for b, arm, case, t in passes:
    if t["expect"]["kind"] in ("number", "record"):
        bold = tuple(sorted({round(n, 2) for s in BOLD.findall(t["answer"] or "") for n in nums(s)}))
        by[(case, t["turn"])].append((arm, bold))
for k, v in sorted(by.items()):
    firsts = {x[1][:1] for x in v if x[1]}
    if len(firsts) > 1:
        print(f"  {k[0]:22} t{k[1]}: " + "; ".join(f"{a}={bo[:4]}" for a, bo in v))

print("\n## (ii) passes whose answer says it could not do / save / read / finish something")
for b, arm, case, t in passes:
    m = FAILWORDS.search(t["answer"] or "")
    if m:
        a = t["answer"]
        i = m.start()
        print(f"  {b} {arm:10} {case:22} t{t['turn']} {t['expect']['kind']:8} ..{a[max(0, i - 80):i + 100]!r}")

print("\n## (iii) passes with a limit, a non-'figures' warning, a non-SUCCESS status or a failed check")
for b, arm, case, t in passes:
    warn = [w.get("code") for w in t["warnings"] if w.get("code") != "figures"]
    bad = [c["check"] for c in t["checks"] if not c["ok"]]
    if t["limits"] or warn or t["status"] != "SUCCESS" or bad:
        print(f"  {b} {arm:10} {case:22} t{t['turn']} limits={t['limits']} warn={warn} status={t['status']} failed_checks={bad}")
figs = collections.Counter((b, arm) for b, arm, case, t in passes if any(w.get("code") == "figures" for w in t["warnings"]))
print(f"  passes after a 'figures' send-back (answer re-asked, final answer scored): {dict(figs)}")

print("\n## (iv) abstain / clarify passes that state a figure >= 10 (not a date or id)")
for b, arm, case, t in passes:
    if t["expect"]["kind"] in ("abstain", "clarify"):
        a = re.sub(r"\b\d{4}-\d{2}-\d{2}\b|\b[A-Z]{1,5}-?\d+\b|\b\d{1,2}:\d{2}\b", " ", t["answer"] or "")
        big = [n for n in nums(a) if abs(n) >= 10 and n not in (2025, 2026)]
        if big:
            print(f"  {b} {arm:10} {case:22} t{t['turn']} {t['expect']['kind']:8} figures {big[:8]}")

print("\n## (vi) 40 random passes (seed 2026)")
random.seed(2026)
for b, arm, case, t in random.sample(passes, 40):
    print(f"--- {b} {arm} {case} t{t['turn']} kind={t['expect']['kind']} expect={json.dumps(t['expect']['value'])[:200]} forbidden={t['expect']['forbidden']}")
    print("    Q: " + t["text"][:200])
    print("    A: " + (t["answer"] or "")[:700].replace("\n", " / "))
