"""Re-score a recorded complex-suite run with a given checkout's scorer, the way the live run
scored it (benchmark/cost/complex.py run_case, 9e182d11 lines 5343-5367), identically for every arm.

usage (one run per process; the checkout is chosen by PYTHONPATH, which must be absolute):
  PYTHONDONTWRITEBYTECODE=1 NO_GCE_CHECK=True PYTHONPATH=<checkout>/src:<checkout> \
    python rescore.py <run_dir> <out.jsonl> [--scorer <patched complex.py>]

What the live scorer was given, and where this script gets it from the records:
  expect      -> cases()[case].turns[turn].expect   (from the checkout: a changed case is re-scored by it)
  answer      -> row.turns[i].answer
  records     -> the earlier rows of the case (calls), as live
  question    -> row.turns[i].text
  context     -> said_in(this turn's requests, [*earlier scored turns' requests of the thread,
                 *heard(told, answer)]); `told` is rebuilt per conversation from the record:
                 each run's task (turn text), every hooked tool call's output (re-executed from the
                 deterministic retail world, reset per case and ticked as the case says), the
                 harness readers' outputs (recorded only when they failed), pushed_context, answer.
  ran/searched/queried/unseen/coding -> calls, native, requests, adapter, variants.codes (as live)
  files       -> the run's kept files, read from the run's file store under a2a/run/<run name>/
                 (records hold only the sizes); None where coding and scripted (never here)
Every turn is compared with the recorded score; differences are written to the output.
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import importlib.util
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("out")
ap.add_argument("--scorer", help="a patched copy of complex.py to score with (loaded in its place)")
ap.add_argument("--files-root", default=None, help="a2a/run folder holding each run's file store")
ap.add_argument("--no-tools", action="store_true", help="do not re-execute tool outputs into told")
ap.add_argument("--rules", help="a rules file (override(case, turn, answer, score, history))")
args = ap.parse_args()
RULES = None
if args.rules:
    _rs = importlib.util.spec_from_file_location("audit_rules", args.rules)
    RULES = importlib.util.module_from_spec(_rs)
    _rs.loader.exec_module(RULES)

if args.scorer:
    # the patched copy is loaded as benchmark.cost.complex itself, so its imports resolve the same
    import benchmark.cost  # noqa: F401

    spec = importlib.util.spec_from_file_location("benchmark.cost.complex", args.scorer)
    cx = importlib.util.module_from_spec(spec)
    sys.modules["benchmark.cost.complex"] = cx
    spec.loader.exec_module(cx)
else:
    from benchmark.cost import complex as cx
from benchmark.cost import approvals, variants
from benchmark.cost import retail as r

CASES = {c.id: c for c in cx.cases()}
run_dir = args.run_dir.rstrip("/")
name = os.path.basename(run_dir)
files_root = args.files_root or os.path.join(os.path.dirname(os.path.dirname(run_dir)), "run")


def load_requests() -> dict[tuple[str, int], list[dict]]:
    out: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    gz, plain = os.path.join(run_dir, "run.requests.jsonl.gz"), os.path.join(run_dir, "run.requests.jsonl")
    opener = (lambda: gzip.open(gz, "rt")) if os.path.exists(gz) else (lambda: open(plain))
    with opener() as fh:
        for line in fh:
            q = json.loads(line)
            out[(q["case"], q["turn"])].append(q)
    for k in out:
        out[k].sort(key=lambda q: q.get("call", 0))
    return out


def kept_files(row_turn: dict) -> tuple[dict[str, bytes], list[str]]:
    """The run's kept files as the live run read them (every file in the run's folder)."""
    names = row_turn.get("files") or {}
    if not names:
        return {}, []
    base = os.path.join(files_root, name, "xdg-data", "trellis", "files", "default", row_turn["user"])
    got: dict[str, bytes] = {}
    for p in glob.glob(os.path.join(base, "*", row_turn["run_id"], "*")):
        if os.path.isfile(p):
            got[os.path.basename(p)] = open(p, "rb").read()
    problems = []
    for n, size in names.items():
        if n not in got:
            problems.append(f"file {n} not found in the file store")
        elif len(got[n]) != size:
            problems.append(f"file {n} is {len(got[n])} bytes, record says {size}")
    return got, problems


def tools_of(case) -> dict[str, object]:
    out = {}
    for t in (*r.TOOLS, *case.tools):
        nm = getattr(getattr(t, "spec", None), "name", None) or getattr(t, "name", None)
        fn = getattr(t, "fn", None)
        if nm and fn:
            out[nm] = fn
    return out


def main() -> None:
    reqs = load_requests()
    w = r.world()
    out = open(args.out, "w")
    n_turns = n_same = 0
    for line in open(os.path.join(run_dir, "run.jsonl")):
        row = json.loads(line)
        case = CASES.get(row["case"])
        kind = cx.adapter_of(row["history"], row.get("adapter"))
        if case is None:
            continue
        coding = variants.codes(kind, row.get("variant", "main"))
        w.reset()
        tools = tools_of(case)
        told: dict[str, list[str]] = collections.defaultdict(list)
        sent: dict[str, list[str]] = collections.defaultdict(list)
        records: list[dict] = []
        turns = row["turns"]
        i = 0
        while i < len(turns):
            # a turn sent beside the one before it (Turn.mode) ran together with it: both runs'
            # hooks fired before either was scored
            group = [turns[i]]
            if i + 1 < len(turns) and case.turns[turns[i + 1]["turn"]].mode is not None:
                group.append(turns[i + 1])
            for _ in range(case.turns[group[0]["turn"]].ticks):
                w.tick()
            notes: list[str] = []
            for t in group:
                thread = t["thread"]
                told[thread].append(str(t["text"]))
                for c in t.get("calls") or []:
                    fn = tools.get(c["tool"])
                    if args.no_tools:
                        continue
                    if fn is None:
                        if c.get("error"):
                            told[thread].append(c["error"])
                        else:
                            notes.append(f"tool {c['tool']} output not recorded, not re-executable")
                        continue
                    if c.get("status") != "ok" and c.get("error"):
                        told[thread].append(c["error"])
                        continue
                    try:
                        told[thread].append(str(fn(**(c.get("args") or {}))))
                    except Exception as exc:  # a call the model made with bad arguments
                        told[thread].append(c.get("error") or f"{type(exc).__name__}: {exc}")
                        notes.append(f"tool {c['tool']} re-executed with an error")
                for rd in t.get("reads") or []:
                    if rd.get("error"):
                        told[thread].append(rd["error"])
                    else:
                        notes.append(f"read {rd.get('tool')} ok: output not recorded")
                if t.get("pushed_context"):
                    told[thread].append(t["pushed_context"])
                if isinstance(t.get("answer"), str) and t["answer"]:
                    told[thread].append(t["answer"])
            for t in group:
                n = t["turn"]
                ct = case.turns[n]
                if ct.expect is None:
                    records.append(t)
                    continue
                q = reqs.get((row["case"], n), [])
                answer = t.get("answer") or ""
                earlier = sent[t["thread"]]
                said = cx.said_in(q, [*earlier, *cx.heard(told[t["thread"]], answer)])
                earlier.append(cx.said_in(q, []))
                used = set(t.get("native") or [])
                calls = t.get("calls") or []
                files, fprob = kept_files(t)
                ran = any(c["tool"] in cx.RAN_CODE and c["status"] == "ok" for c in calls)
                ran = ran or (coding and bool(files or t.get("files")))
                s = cx.score(
                    ct.expect, answer, records, ct.text, said,
                    ran=ran or bool(used & approvals.SHELLS),
                    searched=bool(used & cx.WEB_SEARCH),
                    queried=cx.queried(q) or cx.QUERY_TOOL in used,
                    unseen=kind in cx.CLIS and bool(used & approvals.SHELLS),
                    files=files, coding=coding,
                )
                if RULES is not None:
                    got = RULES.override(row["case"], n, answer, s, row["history"])
                    if got is not None:
                        s, rule = got
                        notes.append(f"rule {rule}")
                rec = t.get("score") or {}
                same = {k: rec.get(k) for k in s} == s and set(rec) == set(s)
                n_turns += 1
                n_same += same
                out.write(json.dumps({
                    "run": name, "arm": name[len("complex-"):name.rfind("-")], "adapter": kind, "variant": row.get("variant", "main"), "case": row["case"], "turn": n,
                    "kind": ct.expect.kind, "recorded": rec, "rescored": s, "same": same,
                    "same_correct": rec.get("correct") == s.get("correct"),
                    "notes": sorted(set(notes)) + fprob,
                    "text_changed": ct.text != t["text"],
                }) + "\n")
                records.append(t)
            i += len(group)
    out.close()
    print(f"{name}: {n_turns} scored turns, {n_same} identical to the record, "
          f"{n_turns - n_same} differ ({cx.__file__})")


main()
