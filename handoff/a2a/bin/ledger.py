"""Sum the spend the runners recorded under $A/out/, one line per process and a total.

usage: ledger.py [--limit USD] [--json]
Exit 0 below the limit, 3 when the total reached it.

Per process (folder $A/out/<suite>-<arm>[-name]/, runner output prefix "run"):
  harness: the runner's own count. complex: max(run.json "usd", sum of run.jsonl + run.replaced.jsonl
           "usd"); run.json is written only when the runner returns, and a case cut by the cap is
           not in run.jsonl (complex.py:5634-5636), so without run.json the line is marked
           UNDERCOUNT. skills/schedules/asking: run.json "usd" (their summary) else the jsonl sum.
           freeconv: run.json "usd"/"spend" if present, else the jsonl rows.
  cli:     for the claude arm, an independent count from the Claude Code CLI's own session files
           (each assistant reply's usage, by message id, priced per request on Haiku 5.5's card,
           the long card past 100k prompt tokens), and the model ids those replies name.
No key, no network. Reads only $A.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import tarfile
import json
import os
import sys

A = os.environ["A2A_HOME"]
_CO = os.environ.get("CHECKOUT") or os.environ["CHECKOUT"]
sys.path[:0] = [_CO + "/src", _CO]
from benchmark.cost import prices  # noqa: E402  (read-only import: the price table)

HAIKU = prices.PRICES["claude-haiku-5-5"]


def _lines(path: str) -> list[dict]:
    opener = open
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path, opener = path + ".gz", gzip.open  # wave.sh gzips run.jsonl once accepted
    if not os.path.exists(path):
        return []
    out = []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def _json(path: str) -> dict | None:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def harness_count(folder: str, suite: str) -> tuple[float, str]:
    base = os.path.join(folder, "run")
    report = _json(base + ".json")
    rows = _lines(base + ".jsonl") + _lines(base + ".replaced.jsonl")
    summed = sum(float(r.get("usd") or 0) for r in rows)
    if report is None:
        return summed, "UNDERCOUNT: no run.json (runner did not return)" if rows or os.path.exists(base + ".jsonl") or os.path.exists(base + ".jsonl.gz") else "not started"
    usd = report.get("usd")
    if usd is None and isinstance(report.get("spend"), (int, float)):
        usd = report["spend"]
    usd = float(usd or 0)
    note = "report"
    if report.get("stopped"):
        note += f"; stopped: {str(report['stopped'])[:80]}"
    return max(usd, summed), note


def claude_cli_count(run_folder: str) -> tuple[float, int, dict[str, int]] | None:
    files = glob.glob(os.path.join(run_folder, "xdg-data", "trellis", "claude", "**", "*.jsonl"), recursive=True)
    # wave.sh packs xdg-data/ once a wave is kept (xdg-data-<utc>.tgz): read the sessions from there
    packed = []
    for tgz in sorted(glob.glob(os.path.join(run_folder, "xdg-data-*.tgz"))):
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.startswith("xdg-data/trellis/claude/") and m.name.endswith(".jsonl"):
                    packed.append([json.loads(l) for l in t.extractfile(m).read().decode().splitlines() if l.strip()])
    if not files and not packed:
        return None
    replies: dict[str, dict] = {}
    for x in (x for f in [*(_lines(f) for f in files), *packed] for x in f):
        if True:
            if x.get("type") != "assistant":
                continue
            m = x.get("message") or {}
            mid = m.get("id") or x.get("uuid")
            u = m.get("usage")
            if not mid or not u:
                continue
            replies[mid] = {"model": m.get("model"), "usage": u}
    usd, models = 0.0, {}
    for r in replies.values():
        u = r["usage"]
        inp = int(u.get("input_tokens") or 0)
        read = int(u.get("cache_read_input_tokens") or 0)
        write = int(u.get("cache_creation_input_tokens") or 0)
        hour = int((u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0)
        out = int(u.get("output_tokens") or 0)
        prompt = inp + read + write
        card = HAIKU.card(prompt)
        usd += prices.dollars(card, input_tokens=prompt, output_tokens=out, cached=read, written=write, written_1h=hour)
        models[str(r["model"])] = models.get(str(r["model"]), 0) + 1
    return usd, len(replies), models


def ledger() -> list[dict]:
    rows = []
    for folder in sorted(glob.glob(os.path.join(A, "out", "*"))):
        if not os.path.isdir(folder):
            continue
        name = os.path.basename(folder)
        suite = name.split("-", 1)[0]
        usd, note = harness_count(folder, suite)
        row = {"process": name, "suite": suite, "harness_usd": round(usd, 6), "note": note}
        cli = claude_cli_count(os.path.join(A, "run", name))
        if cli is not None:
            row |= {"cli_usd": round(cli[0], 6), "cli_replies": cli[1], "cli_models": cli[2]}
        rows.append(row)
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=float, default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    rows = ledger()
    # the spend that counts: the higher of the harness's and the CLI's own count, per process
    total = sum(max(r["harness_usd"], r.get("cli_usd", 0.0)) for r in rows)
    # the metering stand-in's ledgers ($A/meter-*-ledger.json: freeconv's Claude cell): what the
    # key was billed; counted where above the cell's own (harness) figure
    meter = 0.0
    for f in glob.glob(os.path.join(A, "meter-*-ledger.json")):
        try:
            d = json.load(open(f))
        except (OSError, json.JSONDecodeError):
            continue
        jobs = d.get("spent") or d
        for job, v in jobs.items():
            if isinstance(v, dict):
                meter += float(v.get("usd") or 0)
                rows.append({"process": f"meter:{job}", "suite": "meter", "harness_usd": 0.0,
                             "note": f"stand-in ledger usd {float(v.get('usd') or 0):.4f}, refused {v.get('refused')}, unmetered {v.get('unmetered')}"})
    cell = sum(r["harness_usd"] for r in rows if r["process"].startswith("freeconv-claude"))
    total += max(0.0, meter - cell)
    if args.json:
        print(json.dumps({"rows": rows, "total": round(total, 6)}, indent=1))
    else:
        for r in rows:
            extra = ""
            if "cli_usd" in r:
                extra = f"  cli ${r['cli_usd']:.4f} ({r['cli_replies']} replies, models {r['cli_models']})"
            print(f"{r['process']:<34} harness ${r['harness_usd']:.4f}{extra}  [{r['note']}]")
        print(f"TOTAL ${total:.4f}" + (f" of limit ${args.limit:.2f}" if args.limit is not None else ""))
    if args.limit is not None and total >= args.limit:
        print("LIMIT REACHED", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
