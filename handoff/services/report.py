"""What a job ran, for the job log and its step summary (``$GITHUB_STEP_SUMMARY``), keys redacted.

``python report.py table TITLE REPORT.xml... [--meter LEDGER.jsonl]`` prints, from pytest's JUnit
reports: per test file the passed / failed / errors / skipped counts; every skipped test with
its reason (a skip is not a pass), grouped by reason; every failure with the first 600
characters of its assertion; and, from the spend meter's ledger, the model calls, their tokens
and dollars. Exits 1 when a report is missing or holds a failure or an error, else 0.

``python report.py redact`` copies stdin to stdout with keys replaced: every value of the job's
key files (``$SVC_HOME``: the stack's keys.env, the gateway's gateway.env, suite.env) and
anything shaped like a key (``sk-...``, a bearer token, an ``x-api-key`` header).
"""

from __future__ import annotations

import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(x-api-key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(x-bf-vk[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"scen-bootstrap-[0-9a-f]{8,}"),
    re.compile(r"mk_[A-Za-z0-9_\-]{8,}"),
]
FAIL_CHARS = 600
#: terminal colours in the services' logs
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def secrets() -> list[str]:
    home = Path(os.environ.get("SVC_HOME") or f"{os.environ.get('RUNNER_TEMP', '/var/tmp')}/svc")
    found: list[str] = []
    for f in (home / "stack" / "keys.env", home / "gateway" / "gateway.env", home / "suite.env"):
        try:
            text = f.read_text()
        except OSError:
            continue
        for line in text.splitlines():
            name, _, value = line.removeprefix("export ").strip().strip("'\"").partition("=")
            if ("KEY" in name or name.endswith("_VK")) and len(value.strip()) >= 8:
                found.append(value.strip())
    return sorted(set(found), key=len, reverse=True)


def redact(text: str, known: list[str] | None = None) -> str:
    text = ANSI.sub("", text)
    for value in known if known is not None else secrets():
        text = text.replace(value, "<redacted>")
    for pattern in PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + "<redacted>", text)
    return text


def file_of(case: ET.Element) -> str:
    if case.get("file"):
        return case.get("file", "")
    classname = case.get("classname", "")
    parts = classname.split(".")
    # tests.live.test_x or tests.live.test_x.TestClass
    while parts and not parts[-1].startswith("test_"):
        parts.pop()
    return "/".join(parts) + ".py" if parts else classname


def read(reports: list[Path]) -> tuple[dict, list, list, list]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    skips, failures, missing = [], [], []
    for report in reports:
        if not report.is_file():
            missing.append(str(report))
            continue
        for case in ET.parse(report).getroot().iter("testcase"):
            f, name = file_of(case), case.get("name", "")
            outcome = "passed"
            for child in case:
                if child.tag == "skipped":
                    outcome = "skipped"
                    skips.append((f, name, (child.get("message") or child.text or "").strip()))
                elif child.tag in ("failure", "error"):
                    outcome = "failed" if child.tag == "failure" else "errors"
                    said = (child.get("message") or "") + "\n" + (child.text or "")
                    failures.append((f, name, child.tag, said.strip()))
            counts[f][outcome] += 1
            counts[f]["time"] += int(float(case.get("time") or 0))
    return counts, skips, failures, missing


def meter(ledger: Path) -> list[str]:
    if not ledger.is_file():
        return ["", "Model calls: no ledger (no model call reached the meter)."]
    rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    calls = [r for r in rows if r.get("path", "").endswith("/messages") and not r.get("refused")]
    refused = [r for r in rows if r.get("refused")]
    total = defaultdict(int)
    for r in calls:
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                  "cache_creation_input_tokens"):
            total[k] += int(r.get(k) or 0)
    usd = sum(float(r.get("usd") or 0) for r in rows)
    errors = defaultdict(int)
    for r in calls:
        if int(r.get("status") or 0) >= 400:
            errors[r["status"]] += 1
    out = ["", "Model calls (the spend meter between Bifrost and Anthropic, claude-haiku-5-5 prices):",
           "",
           "| calls | input | cache read | cache write | output | USD | other requests | refused |",
           "|---|---|---|---|---|---|---|---|",
           f"| {len(calls)} | {total['input_tokens']} | {total['cache_read_input_tokens']} | "
           f"{total['cache_creation_input_tokens']} | {total['output_tokens']} | {usd:.4f} | "
           f"{len(rows) - len(calls) - len(refused)} | {len(refused)} |"]
    if errors:
        out.append(f"\nAnthropic answered errors: {dict(errors)}")
    for r in refused[:20]:
        out.append(f"- refused {r.get('path')} model={r.get('model')}: {r.get('refused')}")
    return out


def table(title: str, reports: list[Path], ledger: Path | None) -> int:
    counts, skips, failures, missing = read(reports)
    out = [f"## {title}", ""]
    for m in missing:
        out.append(f"**No report {m}**: the suite did not run to its end (see the step's log).")
    sums: dict[str, int] = defaultdict(int)
    if reports:
        out += ["| test file | passed | failed | errors | skipped | seconds |", "|---|---|---|---|---|---|"]
    for f in sorted(counts):
        c = counts[f]
        for k in ("passed", "failed", "errors", "skipped"):
            sums[k] += c[k]
        out.append(f"| {f} | {c['passed']} | {c['failed']} | {c['errors']} | {c['skipped']} | {c['time']} |")
    if reports:
        out.append(f"| **total** | **{sums['passed']}** | **{sums['failed']}** | **{sums['errors']}** | "
                   f"**{sums['skipped']}** | |")
    if skips:
        out += ["", f"Skipped ({len(skips)}), by reason:"]
        by_reason: dict[str, list[str]] = defaultdict(list)
        for f, name, reason in skips:
            by_reason[reason or "(no reason given)"].append(f"{Path(f).stem}::{name}")
        for reason, names in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
            out.append(f"- **{len(names)}** × {reason[:300]}")
            out.append(f"  - {', '.join(names)}")
    if failures:
        out += ["", f"Failures ({len(failures)}):"]
        for f, name, kind, said in failures:
            text = said[:FAIL_CHARS].replace("```", "'''")
            out += [f"- {kind}: `{f}::{name}`", "", "```", text, "```"]
    if ledger is not None:
        out += meter(ledger)
    known = secrets()
    text = redact("\n".join(out), known) + "\n"
    sys.stdout.write(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as s:
            s.write(text)
    return 1 if (missing or sums["failed"] or sums["errors"]) else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["redact"]:
        known = secrets()
        for line in sys.stdin:
            sys.stdout.write(redact(line, known))
        return 0
    if argv[:1] == ["table"] and len(argv) >= 2:
        args, ledger = argv[2:], None
        if "--meter" in args:
            i = args.index("--meter")
            ledger, args = Path(args[i + 1]), args[:i] + args[i + 2:]
        return table(argv[1], [Path(a) for a in args], ledger)
    sys.stderr.write(__doc__ or "")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
