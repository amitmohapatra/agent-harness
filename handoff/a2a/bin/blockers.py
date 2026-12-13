"""Blocker scan: is any adapter silently blocked by the harness? Free, read-only, no network.

usage: blockers.py [NAME ...]        e.g. blockers.py cxA cxB   (default: every NAME under $A/out
                                     except -smoke and -pilot)
Writes $A/report/blockers.jsonl (one hit a line) and $A/report/blockers.md (counts per arm and
class, per category and class, and the recorder gaps).

Classes:
  1told  a tool result with a refused or missing path on a path the harness told the model
         (its working folder, outputs/, /outputs, /large_tool_results/, /skills/, /files/ (stored.py), $HOME, $TMPDIR)
  1other the same on any other path
  2      an answer that says a file could not be saved, opened, found, copied or delivered, or
         that work was left undone
  3      a turn with a step/output limit, a warning, a status other than SUCCESS, or a refusal
  4      a turn that used >= 3 model calls above the median of the arms for the same case and
         turn, or >= 3x their median seconds (complex only: per-turn calls and seconds)
  5      a delivered file that is empty (a turn's "files" entry of 0 bytes)
Where the tool results come from:
  LangChain and openai arms: run.requests.jsonl(.gz), the role "tool" messages of each request
  claude: the CLI's own session files under run/<p>/xdg-data/trellis/claude/*/projects/ (its
          tool_result blocks), each session matched to its case by its prompts
  kimi:   run/<p>/kimi-tools.jsonl, which kimi_watch.py keeps while the run is live (the harness
          deletes Kimi's session logs when a session ends); runs before 2026-12-09T03:10Z have
          none: a recorder gap, said in the table
  skills/schedules/asking: no tool results are recorded by those runners (a recorder gap): only
          classes 2, 3 and 5 apply
"""
from __future__ import annotations

import glob
import gzip
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

A = os.environ["A2A_HOME"]
ARMS = ("react", "react-deep", "langgraph", "graph", "deepagents", "openai", "openai-sandbox", "claude", "kimi")
REFUSED = re.compile(r"Permission denied|EACCES|Errno 13|No such file|FileNotFoundError|ENOENT|"
                     r"can'?t cd|cannot cd|Read-only file system|not accessible|"
                     r"cannot (?:access|open|create|touch) (?:['‘]|/)", re.I)
TOLD = re.compile(r"\boutputs\b|/large_tool_results|/skills/|/files/|/var/lib/trellis/workspaces/|trellis-run_|"
                  r"/home\b|/tmp\b|\$HOME|TMPDIR|working (?:folder|directory)", re.I)
SEG = re.compile(r"\\n|\n|  +")
UNDONE = re.compile(
    r"(?:could ?n[o']t|can ?no?t|can't|unable to|wasn't able to|was not able to|failed to|not able to|"
    r"no way to|don't have (?:a way|access))[^.\n]{0,60}?\b(?:save|saving|open|opening|find|finding|"
    r"copy|copying|deliver|delivering|write|writing|download|access|read|reach)\b[^.\n]{0,60}?"
    r"\b(?:file|folder|outputs?|result|csv|report|document|it|that)\b"
    r"|left (?:it )?undone|did(?:n't| not) (?:finish|complete)|not (?:been )?completed|could not be (?:saved|opened|found|delivered)"
    r"|(?:file|result)[^.\n]{0,40}(?:cut off|truncated|too large)", re.I)
KEY = re.compile(r"(sk-ant-|mk_)[A-Za-z0-9_-]+")
ERR_STATUS = {"ERROR", "TIMEOUT", "CANCELLED", "RAISED", "STOPPED", "REJECTED", "PARTIAL", "PAUSED"}


def clean(text: str, n: int = 160) -> str:
    t = KEY.sub(r"\1REDACTED", str(text)).replace("\n", " ")
    return t[:n]


def window(text: str, m: re.Match, n: int = 160) -> str:
    start = max(0, m.start() - 60)
    return clean(text[start:start + n], n)


def lines(path: str):
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"  # wave.sh gzips run.jsonl once a process is accepted
    if not os.path.exists(path):
        return []
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt") as fh:
        for line in fh:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def arm_of(process: str) -> tuple[str, str, str]:
    suite, rest = process.split("-", 1)
    for arm in sorted(ARMS, key=len, reverse=True):
        if rest == arm or rest.startswith(arm + "-"):
            return suite, arm, rest[len(arm) + 1:]
    return suite, rest, ""


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(text_of(b.get("text") if isinstance(b, dict) and "text" in b else
                                b.get("content") if isinstance(b, dict) else b) for b in content)
    return "" if content is None else json.dumps(content, default=str)


def path_class(text: str, m: re.Match) -> str:
    return "1told" if TOLD.search(segment(text, m)) else "1other"


def segment(text: str, m: re.Match) -> str:
    """The line of the tool result that holds the match (its path is what decides the class)."""
    starts = [x.end() for x in SEG.finditer(text, 0, m.start())]
    start = starts[-1] if starts else 0
    nxt = SEG.search(text, m.end())
    return text[start: nxt.start() if nxt else len(text)]


def refusals(text: str):
    """One (class, snippet) per distinct line with a refused or missing path."""
    seen = set()
    for m in REFUSED.finditer(text):
        seg = segment(text, m)
        if seg in seen:
            continue
        seen.add(seg)
        yield path_class(text, m), clean(seg)


class Scan:
    def __init__(self) -> None:
        self.hits: list[dict] = []
        self.gaps: dict[str, str] = {}

    def hit(self, cls, suite, process, arm, case, turn, text, passed, category, source):
        self.hits.append({"class": cls, "suite": suite, "process": process, "arm": arm, "case": case,
                          "turn": turn, "category": category, "passed": passed, "source": source,
                          "text": clean(text)})

    @staticmethod
    def gap_of(process: str):
        s = Scan()
        s.process(process)
        return s.gaps.get(process)

    # ------------------------------------------------------------------ per process
    def process(self, process: str) -> None:
        suite, arm, _ = arm_of(process)
        folder = os.path.join(A, "out", process)
        rows = lines(os.path.join(folder, "run.jsonl"))
        if suite == "complex":
            self.complex_rows(process, arm, rows)
            self.tool_results(process, arm, rows, folder)
        elif suite in ("skills", "schedules", "asking"):
            self.case_rows(process, suite, arm, rows)
            self.gaps[process] = "no tool results recorded by this runner (classes 1 and 4 not checkable)"
        elif suite == "freeconv":
            self.freeconv_rows(process, rows)

    def complex_rows(self, process, arm, rows):
        for r in rows:
            if r.get("not_applicable"):
                continue
            for t in r.get("turns", []):
                case, turn, cat = r["case"], t.get("turn"), r.get("category")
                passed = (t.get("score") or {}).get("correct")
                ans = t.get("answer") or ""
                for m in UNDONE.finditer(ans):
                    self.hit("2", "complex", process, arm, case, turn, window(ans, m), passed, cat, "answer")
                bits = []
                if t.get("limits"):
                    bits.append(f"limits {t['limits']}")
                if t.get("status") != "SUCCESS":
                    bits.append(f"status {t.get('status')} {t.get('error_code') or ''}: {t.get('error') or ''}")
                for w in t.get("warnings") or []:
                    bits.append(f"warning: {w if isinstance(w, str) else json.dumps(w, default=str)}")
                for b in bits:
                    self.hit("3", "complex", process, arm, case, turn, b, passed, cat, "row")
                for name, size in (t.get("files") or {}).items():
                    if not size:
                        self.hit("5", "complex", process, arm, case, turn, f"file {name} is empty", passed, cat, "row")
                for c in t.get("calls") or []:
                    if c.get("status") not in (None, "ok"):
                        txt = f"tool {c.get('tool')} status {c.get('status')} args {json.dumps(c.get('args'), default=str)}"
                        m = REFUSED.search(txt)
                        if m:
                            self.hit(path_class(txt, m), "complex", process, arm, case, turn, txt, passed, cat, "call")

    def tool_results(self, process, arm, rows, folder):
        index = {(r["case"], t.get("turn")): (r.get("category"), (t.get("score") or {}).get("correct"))
                 for r in rows if not r.get("not_applicable") for t in r.get("turns", [])}
        if arm == "claude":
            self.claude_results(process, rows, index)
            return
        if arm == "kimi":
            self.kimi_results(process, rows, index)
            return
        reqs = os.path.join(folder, "run.requests.jsonl")
        reqs = reqs if os.path.exists(reqs) else reqs + ".gz"
        if not os.path.exists(reqs):
            self.gaps[process] = "no request log: tool results not checkable"
            return
        seen = set()
        for q in lines(reqs):
            case, turn = q.get("case"), q.get("turn")
            cat, passed = index.get((case, turn), (None, None))
            for msg in q.get("messages") or []:
                if not isinstance(msg, dict) or msg.get("role") != "tool":
                    continue
                text = text_of(msg.get("content"))
                h = (case, hashlib.sha1(text.encode("utf-8", "replace")).hexdigest())
                if h in seen:
                    continue
                seen.add(h)
                for cls, snip in refusals(text):
                    self.hit(cls, "complex", process, arm, case, turn, snip, passed, cat, "tool result")

    def claude_results(self, process, rows, index):
        files = glob.glob(os.path.join(A, "run", process, "xdg-data", "trellis", "claude", "*", "projects", "**", "*.jsonl"), recursive=True)
        if not files:
            self.gaps[process] = "no Claude CLI session files: tool results not checkable"
            return
        by_text = defaultdict(list)
        for r in rows:
            for t in r.get("turns", []):
                by_text[(t.get("text") or "").strip()].append((r["case"], t.get("turn")))
        unmatched = 0
        for f in files:
            current = (None, None)
            case_hint = None
            for x in lines(f):
                m = x.get("message") or {}
                if x.get("type") == "user" and isinstance(m.get("content"), str):
                    prompt = m["content"].strip()
                    cands = [k for txt, ks in by_text.items() if txt and txt in prompt for k in ks]
                    if case_hint:
                        same = [k for k in cands if k[0] == case_hint]
                        cands = same or cands
                    if cands:
                        current = cands[0]
                        case_hint = current[0]
                    else:
                        unmatched += 1
                    continue
                if x.get("type") == "user" and isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if not isinstance(b, dict) or b.get("type") != "tool_result":
                            continue
                        text = text_of(b.get("content"))
                        cat, passed = index.get(current, (None, None))
                        for cls, snip in refusals(text):
                            self.hit(cls, "complex", process, "claude", current[0], current[1],
                                     snip, passed, cat, "CLI tool_result" + (" is_error" if b.get("is_error") else ""))
        if unmatched:
            self.gaps[process] = f"{unmatched} CLI prompts not matched to a case turn"

    def kimi_results(self, process, rows, index):
        path = os.path.join(A, "run", process, "kimi-tools.jsonl")
        if not os.path.exists(path):
            self.gaps[process] = ("RECORDER GAP: Kimi's own tool calls and results are not kept (the harness "
                                  "deletes each session's log: acp.py:521-529; kimi_watch.py keeps them from "
                                  "2026-12-09T03:10Z on)")
            return
        by_text = defaultdict(list)
        for r in rows:
            for t in r.get("turns", []):
                by_text[(t.get("text") or "").strip()].append((r["case"], t.get("turn")))
        current: dict[str, tuple] = {}
        for x in lines(path):
            raw, f = x.get("raw") or "", x.get("file")
            if x.get("type") == "turn.prompt":
                cands = [k for txt, ks in by_text.items() if txt and txt in raw for k in ks]
                if cands:
                    current[f] = cands[0]
                continue
            key = current.get(f, (None, None))
            cat, passed = index.get(key, (None, None))
            for cls, snip in refusals(raw):
                self.hit(cls, "complex", process, "kimi", key[0], key[1], snip, passed, cat, "Kimi record")

    def case_rows(self, process, suite, arm, rows):
        for r in rows:
            case, cat, passed = r.get("case"), r.get("category"), r.get("passed")
            for i, ans in enumerate(r.get("answers") or []):
                for m in UNDONE.finditer(ans or ""):
                    self.hit("2", suite, process, arm, case, i, window(ans, m), passed, cat, "answer")
            for i, st in enumerate(r.get("statuses") or []):
                if st != "SUCCESS":
                    self.hit("3", suite, process, arm, case, i, f"status {st}", passed, cat, "row")
            for i, ws in enumerate(r.get("warnings") or []):
                for w in ws if isinstance(ws, list) else [ws]:
                    self.hit("3", suite, process, arm, case, i, f"warning: {w}", passed, cat, "row")

    def freeconv_rows(self, process, rows):
        for r in rows:
            arm, case, turn = r.get("adapter"), r.get("conversation"), r.get("turn")
            cat, passed = f"{r.get('conversation')}:{r.get('need')}", r.get("verdict")
            ans = r.get("answer") or ""
            for m in UNDONE.finditer(ans):
                self.hit("2", "freeconv", process, arm, case, turn, window(ans, m), passed, cat, "answer")
            if r.get("status") not in (None, "SUCCESS"):
                self.hit("3", "freeconv", process, arm, case, turn, f"status {r.get('status')}: {r.get('error') or ''}", passed, cat, "row")
            for w in r.get("warnings") or []:
                self.hit("3", "freeconv", process, arm, case, turn, f"warning: {w}", passed, cat, "row")

    # ------------------------------------------------------------------ class 4, per batch
    def outliers(self, name: str) -> None:
        per = defaultdict(dict)
        cats = {}
        for arm in ARMS:
            p = f"complex-{arm}-{name}"
            for r in lines(os.path.join(A, "out", p, "run.jsonl")):
                if r.get("not_applicable"):
                    continue
                for t in r.get("turns", []):
                    per[(r["case"], t.get("turn"))][arm] = (t.get("model_calls") or 0, t.get("seconds") or 0,
                                                            (t.get("score") or {}).get("correct"), p)
                    cats[(r["case"], t.get("turn"))] = r.get("category")
        for key, by in per.items():
            if len(by) < 3:
                continue
            calls_med = statistics.median(v[0] for v in by.values())
            secs_med = statistics.median(v[1] for v in by.values())
            for arm, (calls, secs, passed, p) in by.items():
                why = []
                if calls >= calls_med + 3:
                    why.append(f"{calls} model calls vs median {calls_med:g}")
                if secs_med > 0 and secs >= 3 * secs_med:
                    why.append(f"{secs:.1f} s vs median {secs_med:.1f} s")
                if why:
                    self.hit("4", "complex", p, arm, key[0], key[1], "; ".join(why), passed, cats[key], "row")


def gate(process: str) -> tuple[int, int, list[dict]]:
    """For accept.py: (class 1told hits, class 5 hits, every hit) of one process."""
    s = Scan()
    s.process(process)
    return (sum(h["class"] == "1told" for h in s.hits), sum(h["class"] == "5" for h in s.hits), s.hits)


def table(rows: list[dict], key: str, classes: list[str]) -> list[str]:
    c = Counter((h[key], h["class"]) for h in rows)
    keys = sorted({h[key] for h in rows}, key=str)
    out = [f"| {key} | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for k in keys:
        out.append(f"| {k} | " + " | ".join(str(c.get((k, cl), 0)) for cl in classes) + " |")
    return out


def main() -> None:
    names = sys.argv[1:]
    procs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(A, "out", "*")) if os.path.isdir(p))
    if names:
        procs = [p for p in procs if arm_of(p)[2] in names]
    else:
        procs = [p for p in procs if not p.endswith(("-smoke", "-pilot"))]
        names = sorted({arm_of(p)[2] for p in procs if p.startswith("complex-")})
    s = Scan()
    for p in procs:
        s.process(p)
    for n in names:
        s.outliers(n)
    os.makedirs(os.path.join(A, "report"), exist_ok=True)
    with open(os.path.join(A, "report", "blockers.jsonl"), "w") as fh:
        for h in s.hits:
            fh.write(json.dumps(h) + "\n")
    classes = ["1told", "1other", "2", "3", "4", "5"]
    md = ["# Blocker scan", "", f"Processes: {len(procs)} ({', '.join(names)}). Hits: {len(s.hits)}. "
          "Classes: 1told refused/missing path the harness told the model; 1other any other path; "
          "2 answer says a file could not be saved/opened/found/copied/delivered or work left undone; "
          "3 limit, warning, non-success status or refusal; 4 calls >= median+3 or seconds >= 3x median "
          "of the arms (same case and turn); 5 empty delivered file.", "",
          "## Per arm (all suites)", ""]
    md += table(s.hits, "arm", classes)
    for suite in sorted({h["suite"] for h in s.hits}):
        md += ["", f"## Per category, {suite}", ""]
        md += table([h for h in s.hits if h["suite"] == suite], "category", classes)
    md += ["", "## Hits in classes 1 and 5 (all), and failed turns in class 2", ""]
    for h in s.hits:
        if h["class"] in ("1told", "1other", "5") or (h["class"] == "2" and h["passed"] is False):
            md.append(f"- [{h['class']}] {h['process']} {h['case']}#{h['turn']} passed={h['passed']} ({h['source']}): {h['text']}")
    md += ["", "## Recorder gaps", ""]
    md += [f"- {p}: {g}" for p, g in sorted(s.gaps.items())] or ["- none"]
    with open(os.path.join(A, "report", "blockers.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"{len(s.hits)} hits over {len(procs)} processes -> {A}/report/blockers.md")


if __name__ == "__main__":
    main()
