"""A round's recorded runs read back and scored again, offline: no model, no network.

A run is the files ``python -m benchmark.cost.complex --out <stem>`` (or ``.schedules``)
writes: ``<stem>.jsonl`` (a row per case), ``<stem>.json`` (the report: its suite) and, for the
``complex`` suite, ``<stem>.requests.jsonl`` (every captured request). Either JSON-lines file
gzipped (``<stem>.jsonl.gz``, ``<stem>.requests.jsonl.gz``) will do. A round is a folder of
runs, at any depth.

Each ``complex`` row keeps every input its turns were scored on besides its requests: what each
conversation was told (``told``), each kept file's bytes (``kept``) and ``scored_with`` — so
:func:`rescored` scores every turn again with this checkout's cases and scorer
(:func:`benchmark.cost.complex.turn_score`, the one the live run calls), and a ``schedules``
row keeps its chat (``chat``), which its case's check reads again. A row recorded before the
runs kept these is refused, as is a line that is no JSON object: :class:`RecordingError`, with
its file and line, never skipped. Every file is read a line at a time; a case's requests are
joined to its row as the two files are read, both in the order the run wrote them.

A round's report (:func:`report`) is a row per turn (a ``schedules`` case is one), as a CSV and
as JSON lines, with a markdown summary: per arm, per category and per arm and category, then
every failed turn with its cause, as far as its record shows it (:func:`cause`).

    python -m benchmark.cost.recorded rescore ROUND
    python -m benchmark.cost.recorded report ROUND NAME [--out FOLDER] [--rescored]
"""

from __future__ import annotations

import argparse
import base64
import binascii
import collections
import csv
import gzip
import json
import logging
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Final

log = logging.getLogger("benchmark.cost.recorded")

#: The suites whose runs are read back.
SUITES: Final = ("complex", "schedules")
#: What a ``complex`` turn's row holds once the runs keep every input of its score.
KEPT_INPUTS: Final = ("told", "kept", "scored_with")


#: The categories whose turns name a feature (``Turn.uses``): their rows say apart whether the
#: feature works and whether the model used it.
FEATURE_CATEGORIES: Final = ("native", "hitl", "hitl_end", "layers")
#: A failed turn's cause, as its record shows it; ``scorer-or-test-case`` is a reader's call,
#: never filled from the record.
CAUSES: Final = ("harness", "model", "scorer-or-test-case", "provider", "not classified")
#: What a tool call's error says when the run's environment refused it (a path it may not
#: read or write): a blocker of the harness's, not the model's.
BLOCKED: Final = re.compile(
    r"Permission (?:Error|denied)|Cannot access file|Read-only file system|\bE(?:ACCES|ROFS)\b"
    r"|Operation not permitted",
    re.IGNORECASE,
)
#: The errors that are the model's own, by the error's code: it refused to answer.
MODEL_ERRORS: Final = frozenset({"ModelRefusalError"})
#: Where a round's report goes, in a folder of its name.
RESULTS: Final = Path(__file__).parent / "results"
#: The report's columns, a row per turn.
COLUMNS: Final[tuple[str, ...]] = (
    "sha", "adapter", "suite", "category", "case", "turn", "sandbox", "memory", "input",
    "output", "result", "score_detail", "cause", "conversation", "input_tokens",
    "output_tokens", "cached_read_tokens", "cache_write_tokens", "usd", "seconds",
    "model_calls", "tool_calls", "tools_used", "limit_hit", "feature_works", "model_used_it",
)  # fmt: skip


class RecordingError(ValueError):
    """A recording that cannot be read back as the runs write it: its file, its line (1-based;
    0: the file as a whole) and why."""

    def __init__(self, path: Path, line: int, why: str) -> None:
        super().__init__(f"{path}:{line}: {why}")
        self.path, self.line, self.why = path, line, why


@dataclass(frozen=True)
class Run:
    """A recorded run: its rows' file, its report and its requests' file (if any)."""

    rows: Path
    report: dict[str, Any]
    requests: Path | None

    @property
    def suite(self) -> str:
        return str(self.report.get("suite"))

    @property
    def name(self) -> str:
        stem = _stem(self.rows)
        return stem.parent.name if stem.name == "run" else stem.name


@dataclass
class Rescored:
    """A turn (``complex``) or a case (``schedules``, ``turn`` ``None``) scored again: where its
    row is, the score recorded and the score now."""

    run: Run
    line: int
    row: dict[str, Any]
    turn: int | None
    recorded: Any
    now: Any
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def flipped(self) -> bool:
        return self.recorded != self.now


def _opened(path: Path) -> IO[str]:
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def lines(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Each JSON object of a JSON-lines file (gzipped or not) with its line number; a blank
    line is passed over, a line that is no JSON object is a :class:`RecordingError`."""
    with _opened(path) as fh:
        for n, text in enumerate(fh, 1):
            if not text.strip():
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RecordingError(path, n, f"not JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise RecordingError(path, n, f"a {type(value).__name__}, not a JSON object")
            yield n, value


def _stem(rows: Path) -> Path:
    """A rows file's ``<stem>``: ``<stem>.jsonl``, or ``<stem>.jsonl.gz`` gzipped."""
    return Path(str(rows).removesuffix(".gz")).with_suffix("")


def runs(root: Path) -> list[Run]:
    """The runs under ``root`` (a run's rows file, or a folder of them at any depth), in path
    order: each rows file (gzipped or not) with its report beside it; a report that is
    unreadable or of a suite not read back, or a run's rows both plain and gzipped, is a
    :class:`RecordingError`."""
    if root.is_file():
        found = [root]
    else:
        found = sorted(
            p for z in ("", ".gz") for p in root.rglob(f"*.jsonl{z}")
            if not p.name.endswith(tuple(f"{s}.jsonl{z}" for s in (".requests", ".replaced")))
        )  # fmt: skip
    if not found:
        raise RecordingError(root, 0, "no run's rows (<stem>.jsonl) here")
    out = []
    for rows in found:
        stem = _stem(rows)
        if rows.suffix == ".gz" and stem.with_suffix(".jsonl") in found:
            raise RecordingError(rows, 0, f"both {stem}.jsonl and this: which is the run's?")
        report_path = stem.with_suffix(".json")
        try:
            report = json.loads(report_path.read_text())
        except FileNotFoundError as exc:
            raise RecordingError(report_path, 0, "no report beside the run's rows") from exc
        except json.JSONDecodeError as exc:
            raise RecordingError(report_path, exc.lineno, f"not JSON: {exc.msg}") from exc
        if report.get("suite") not in SUITES:
            raise RecordingError(report_path, 0, f"suite {report.get('suite')!r}, not {SUITES}")
        asked = [Path(f"{stem}.requests.jsonl{z}") for z in ("", ".gz")]
        out.append(Run(rows, report, next((p for p in asked if p.exists()), None)))
    return out


def with_requests(run: Run) -> Iterator[tuple[int, dict[str, Any], list[dict[str, Any]]]]:
    """Each row of ``run`` (its line, the row) with its case's requests, read beside it: both
    files hold the cases in the order they ran, so a case's requests are the lines that follow
    the last case's. A request of a case that is not the row's, nor a later one, is out of
    order; a request no row reads is left over — each a :class:`RecordingError`."""
    where = run.requests or run.rows
    asked = lines(run.requests) if run.requests is not None else iter(())
    pending = next(asked, None)
    done: set[str] = set()
    for n, row in lines(run.rows):
        case = row.get("case")
        if not isinstance(case, str) or not isinstance(row.get("turns"), list):
            raise RecordingError(run.rows, n, "a row with no case or no turns")
        mine = []
        while pending is not None and pending[1].get("case") == case:
            mine.append(pending[1])
            pending = next(asked, None)
        if pending is not None and pending[1].get("case") in done:
            raise RecordingError(
                where, pending[0], f"a request of {pending[1].get('case')} out of order"
            )
        done.add(case)
        yield n, row, mine
    if pending is not None:
        raise RecordingError(
            where, pending[0], f"a request of {pending[1].get('case')}: no row reads it"
        )


def _complex(run: Run, cases: Mapping[str, Any]) -> Iterator[Rescored]:
    from benchmark.cost import complex as cx

    for n, row, requests in with_requests(run):
        if row.get("not_applicable"):
            continue
        case = cases.get(row["case"])
        if case is None:
            raise RecordingError(run.rows, n, f"case {row['case']} is not in this checkout")
        try:
            kind = cx.adapter_of(row["history"], row.get("adapter"))
            if cx.needs_code(case, kind, row.get("variant") or "main"):
                continue  # not applicable now: the case needs code its arm has not
            yield from _complex_row(run, n, row, requests, case)
        except (KeyError, IndexError, TypeError, binascii.Error) as exc:
            raise RecordingError(run.rows, n, f"malformed: {exc!r}") from exc


def _complex_row(
    run: Run, n: int, row: dict[str, Any], requests: Sequence[dict[str, Any]], case: Any
) -> Iterator[Rescored]:
    """A ``complex`` row's scored turns, scored again (``requests``: its case's)."""
    from benchmark.cost import complex as cx

    by_turn: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for q in requests:
        by_turn[int(q["turn"])].append(q)
    heard = cx.Heard()
    records: list[dict[str, Any]] = []
    kind = cx.adapter_of(row["history"], row.get("adapter"))
    for t in row["turns"]:
        lacking = [k for k in KEPT_INPUTS if k not in t]
        if lacking:
            raise RecordingError(
                run.rows, n, f"{row['case']} turn {t.get('turn')} lacks {lacking}: recorded "
                "before the runs kept every input of a score",
            )  # fmt: skip
        turn = case.turns[t["turn"]]
        heard.told.setdefault(t["thread"], []).extend(t["told"])
        if turn.expect is not None:
            asked = sorted(by_turn.get(t["turn"], []), key=lambda q: q.get("call", 0))
            context = heard.context(t["thread"], asked, t["answer"])
            kept = {k: base64.b64decode(v) for k, v in t["kept"].items()}
            now = cx.turn_score(
                turn, t, records, context, asked, kind=kind, kept=kept, history=row["history"]
            )
            then = t.get("score") or {}
            yield Rescored(run, n, row, t["turn"], then.get("correct"), now["correct"], now)
        records.append(t)


def _schedules(run: Run, cases: Mapping[str, Any]) -> Iterator[Rescored]:
    from benchmark.cost.schedules import Chat

    for n, row in lines(run.rows):
        case = cases.get(str(row.get("case")))
        if case is None:
            raise RecordingError(run.rows, n, f"case {row.get('case')} is not in this checkout")
        if "chat" not in row:
            raise RecordingError(
                run.rows, n, f"{row['case']} lacks its chat: recorded before the runs kept it"
            )
        try:
            chat = Chat.of(row["chat"])
        except (KeyError, TypeError, ValueError) as exc:  # a schedule pydantic refuses too
            raise RecordingError(run.rows, n, f"malformed chat: {exc!r}") from exc
        problems = case.check(chat)
        yield Rescored(run, n, row, None, row.get("passed"), not problems, {"problems": problems})


def _cases(suite: str) -> dict[str, Any]:
    if suite == "complex":
        from benchmark.cost import complex as cx

        return {c.id: c for c in cx.cases()}
    from benchmark.cost import schedules

    return {c.id: c for c in schedules.cases()}


def rescored(root: Path) -> Iterator[Rescored]:
    """Every scored turn (and ``schedules`` case) of every run under ``root``, scored again by
    this checkout, a run after another."""
    readers: dict[str, Callable[[Run, Mapping[str, Any]], Iterator[Rescored]]] = {
        "complex": _complex,
        "schedules": _schedules,
    }
    cases: dict[str, dict[str, Any]] = {}
    for run in runs(root):
        if run.suite not in cases:
            cases[run.suite] = _cases(run.suite)
        yield from readers[run.suite](run, cases[run.suite])


def arm(row: Mapping[str, Any], report: Mapping[str, Any]) -> str:
    """The round's name of a row's arm: its adapter, with its variant unless ``main``
    (``react-deep``)."""
    adapter = row.get("adapter") or report.get("adapter") or "?"
    variant = row.get("variant") or report.get("variant") or "main"
    return str(adapter) if variant == "main" else f"{adapter}-{variant}"


def flips(found: Iterable[Rescored]) -> str:
    """The turns whose score changed, and each arm's passes recorded and now (``found`` read
    once, as it comes: only the changed turns are kept)."""
    out = []
    totals: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    seen = changed = 0
    for x in found:
        seen += 1
        changed += x.flipped
        name = arm(x.row, x.run.report)
        kept = totals[name]
        kept[0] += x.recorded is True
        kept[1] += x.recorded is not None
        kept[2] += x.now is True
        kept[3] += x.now is not None
        if x.flipped:
            where = f"{x.row['case']}" + ("" if x.turn is None else f" t{x.turn}")
            out.append(f"{name:<14} {where:<24} {x.recorded} -> {x.now}  ({x.run.rows}:{x.line})")
    out.append("")
    out.append(f"{'arm':<14} {'recorded':>12} {'now':>12}")
    for name, (a, b, c, d) in sorted(totals.items()):
        out.append(f"{name:<14} {f'{a}/{b}':>12} {f'{c}/{d}':>12}")
    out.append(f"{changed} of {seen} scores changed")
    return "\n".join(out) + "\n"


def cause(t: Mapping[str, Any]) -> str:
    """Why a failed turn failed, where its record shows it mechanically: the provider's side
    (:func:`benchmark.cost.complex.provider_failed`), the model's refusal (its error's code:
    :data:`MODEL_ERRORS`), the harness's (an exception out of the run, or a call its
    environment refused: :data:`BLOCKED`); otherwise ``not classified``."""
    from benchmark.cost import complex as cx

    if cx.provider_failed(t):
        return "provider"
    if t.get("error_code") in MODEL_ERRORS:
        return "model"
    tried = [*t.get("calls", ()), *t.get("reads", ())]
    if t.get("status") == "RAISED" or any(BLOCKED.search(c.get("error") or "") for c in tried):
        return "harness"
    return "not classified"


def _detail(t: Mapping[str, Any]) -> str:
    """What a turn's score and checks found against it, short."""
    score = t.get("score") or {}
    found = {k: v for k, v in score.items() if v and k not in ("kind", "correct")}
    failed = [f"{c['check']}: {c.get('why')} ({c.get('found')})" for c in t.get("checks", ())
              if not c["ok"]]  # fmt: skip
    return json.dumps({**found, **({"checks": failed} if failed else {})}, default=str)


def _result(t: Mapping[str, Any]) -> str:
    """``fail``: the turn failed (:func:`benchmark.cost.complex.turn_failed`: its score, a
    harness check, or how its run ended); ``pass``: its strict score passed and nothing failed;
    else ``not scored`` (no strict score) or ``not applicable``."""
    from benchmark.cost import complex as cx

    score = t.get("score") or {}
    if score.get("not_applicable"):
        return "not applicable"
    if cx.turn_failed(t):
        return "fail"
    return "pass" if score.get("correct") else "not scored"


def _usd(t: Mapping[str, Any], model: str | None) -> float | None:
    """The turn's spend as its run recorded it, else its tokens priced (``None``: no price)."""
    from benchmark.cost import complex as cx
    from benchmark.cost import prices

    if t.get("usd") is not None:
        return float(t["usd"])
    price = prices.price_of(model or "")
    if price is None:
        return None
    spend = cx.Spend(price, None)
    spend.add(t["input_tokens"], t["output_tokens"], t.get("cached_tokens") or 0,
              t.get("cache_written_tokens") or 0, max(t.get("model_calls") or 0, 1),
              written_1h=t.get("cache_written_1h_tokens") or 0)  # fmt: skip
    return round(spend.usd, 6)


def _complex_turns(run: Run, n: int, row: dict[str, Any]) -> Iterator[dict[str, Any]]:
    from benchmark.cost import complex as cx
    from benchmark.cost import variants

    adapter = cx.adapter_of(row["history"], row.get("adapter"))
    variant = row.get("variant") or run.report.get("variant") or "main"
    for t in row["turns"]:
        result = _result(t)
        calls = [str(c["tool"]) for c in t["calls"]]
        coding = (t.get("scored_with") or {}).get("coding", variants.codes(adapter, variant))
        featured = row["category"] in FEATURE_CATEGORIES and "feature_used" in t
        yield {
            "sha": row.get("sha") or run.report.get("sha"), "adapter": arm(row, run.report),
            "suite": run.suite, "category": row["category"], "case": row["case"],
            "turn": t["turn"], "sandbox": "on" if coding else "off", "memory": row["history"],
            "input": t["text"], "output": t["answer"], "result": result,
            "score_detail": _detail(t),
            "cause": cause(t) if result == "fail" else "",
            "conversation": f"{run.rows}:{n} turn {t['turn']}",
            "input_tokens": t["input_tokens"], "output_tokens": t["output_tokens"],
            "cached_read_tokens": t.get("cached_tokens") or 0,
            "cache_write_tokens": t.get("cache_written_tokens") or 0,
            "usd": _usd(t, row.get("model") or run.report.get("model")),
            "seconds": t["seconds"], "model_calls": t["model_calls"], "tool_calls": len(calls),
            "tools_used": ";".join(sorted({*calls, *t.get("native", ())})),
            "limit_hit": ";".join(t.get("limits", ())),
            # the feature works: offered to the model and every harness check of the turn holds
            "feature_works": (t.get("feature_offered") is not False
                              and all(c["ok"] for c in t.get("checks", ())))
            if featured else None,
            "model_used_it": t["feature_used"] if featured else None,
        }  # fmt: skip


def _schedules_turns(run: Run, n: int, row: dict[str, Any]) -> Iterator[dict[str, Any]]:
    tools = [str(c[0]) for turn in row["calls"] for c in turn]
    yield {
        "sha": row.get("sha") or run.report.get("sha"), "adapter": arm(row, run.report),
        "suite": run.suite, "category": row["category"], "case": row["case"], "turn": None,
        "sandbox": None, "memory": None, "input": None, "output": (row["answers"] or [""])[-1],
        "result": "pass" if row["passed"] else "fail",
        "score_detail": json.dumps({"problems": row["problems"]}),
        "cause": "" if row["passed"] else "not classified",
        "conversation": f"{run.rows}:{n}", "input_tokens": row["input_tokens"],
        "output_tokens": row["output_tokens"], "cached_read_tokens": row.get("cached_tokens") or 0,
        "cache_write_tokens": None, "usd": row.get("usd"), "seconds": row["seconds"],
        "model_calls": row["model_calls"], "tool_calls": len(tools),
        "tools_used": ";".join(sorted(set(tools))), "limit_hit": "",
        "feature_works": None, "model_used_it": None,
    }  # fmt: skip


def turns(root: Path, *, now: bool = False) -> Iterator[dict[str, Any]]:
    """The report's rows (:data:`COLUMNS`) of every run under ``root``, a turn at a time, as
    recorded or (``now``) with each score this checkout gives (:func:`rescored`: a pass over
    the round before, keeping only the scores that changed). A row the report cannot read is
    a :class:`RecordingError`, with its file and line."""
    again: dict[tuple[str, int, int | None], dict[str, Any]] = {}
    if now:
        again = {(str(x.run.rows), x.line, x.turn): x.detail for x in rescored(root) if x.flipped}
    readers = {"complex": _complex_turns, "schedules": _schedules_turns}
    for run in runs(root):
        for n, row in lines(run.rows):
            if row.get("not_applicable"):
                continue
            try:
                if (case := again.get((str(run.rows), n, None))) is not None:  # a schedules case
                    row |= {"passed": not case["problems"], "problems": case["problems"]}
                for t in row["turns"] if run.suite == "complex" else ():
                    if (score := again.get((str(run.rows), n, t["turn"]))) is not None:
                        t["score"] = score
                for out in readers[run.suite](run, n, row):
                    yield {k: out[k] for k in COLUMNS}
            except (KeyError, IndexError, TypeError) as exc:
                raise RecordingError(run.rows, n, f"malformed: {exc!r}") from exc


class _Group:
    """A summary cell: its turns' results, tokens, spend and seconds."""

    def __init__(self) -> None:
        self.passed = self.failed = self.other = self.tokens_in = self.tokens_out = 0
        self.usd = 0.0
        self.priced = True
        self.seconds: list[float] = []

    def add(self, x: Mapping[str, Any]) -> None:
        self.passed += x["result"] == "pass"
        self.failed += x["result"] == "fail"
        self.other += x["result"] not in ("pass", "fail")
        self.tokens_in += x["input_tokens"] or 0
        self.tokens_out += x["output_tokens"] or 0
        self.usd += x["usd"] or 0.0
        self.priced &= x["usd"] is not None
        self.seconds.append(float(x["seconds"] or 0.0))

    def line(self, name: str) -> str:
        from benchmark.cost import stats

        rate = stats.interval([1.0] * self.passed + [0.0] * self.failed)
        p50, p95 = stats.percentile(self.seconds, 50), stats.percentile(self.seconds, 95)
        return (
            f"| {name} | {self.passed} | {self.failed} | {self.other} | {stats.shown(rate, 2)} "
            f"| {self.tokens_in:,} | {self.tokens_out:,} "
            f"| {f'{self.usd:.4f}' if self.priced else f'{self.usd:.4f} (part priced)'} "
            f"| {p50 or 0:.1f} | {p95 or 0:.1f} |"
        )


def report(root: Path, out: Path, *, now: bool = False) -> dict[str, Path]:
    """The round under ``root`` reported into ``out`` (:func:`turns`): ``turns.csv``,
    ``turns.jsonl`` and ``summary.md``; written a row at a time, only the summary's sums and
    each turn's seconds kept. Returns each file's path."""
    from benchmark.cost import complex as cx

    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / k for k in ("turns.csv", "turns.jsonl", "summary.md")}
    kinds = ("arm", "category", "arm x category")
    groups: dict[str, dict[str, _Group]] = {k: collections.defaultdict(_Group) for k in kinds}
    fails: list[str] = []
    shas: set[str] = set()
    with paths["turns.csv"].open("w", newline="") as c, paths["turns.jsonl"].open("w") as j:
        table: csv.DictWriter[str] = csv.DictWriter(c, fieldnames=COLUMNS)
        table.writeheader()
        for x in turns(root, now=now):
            table.writerow(x)
            j.write(json.dumps(x, default=str) + "\n")
            shas.add(str(x["sha"]))
            for kind, key in (("arm", x["adapter"]), ("category", x["category"]),
                              ("arm x category", f"{x['adapter']} / {x['category']}")):  # fmt: skip
                groups[kind][key].add(x)
            if x["result"] == "fail":
                where = x["case"] + ("" if x["turn"] is None else f" t{x['turn']}")
                fails.append(f"| {x['adapter']} | {where} | {x['cause']} | {x['conversation']} "
                             f"| {x['score_detail'][:160].replace('|', '/')} |")  # fmt: skip
    head = ["| {} | pass | fail | not scored or n/a | pass rate | input tokens | output tokens "
            "| $ | p50 s | p95 s |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    md = [f"# Round report: {root.name}", "",
          f"Recorded at commit {', '.join(sorted(shas))}; scores "
          + (f"as commit {cx.checkout_sha()} gives them" if now else "as recorded") + ". "
          "A turn passes when its strict score passes and nothing failed; it fails when its "
          "score, a harness check or how its run ended failed; a turn with no strict score "
          "and nothing failed is not scored. Pass rate: passes over passes and fails, ± its "
          "95% interval; seconds per turn.", ""]  # fmt: skip
    for kind, cells in groups.items():
        md += [f"## By {kind}", "", head[0].format(kind), head[1]]
        md += [cells[k].line(k) for k in sorted(cells)] + [""]
    md += [f"## Failed turns ({len(fails)})", "", "| arm | turn | cause | conversation | detail |",
           "|---|---|---|---|---|", *fails]  # fmt: skip
    paths["summary.md"].write_text("\n".join(md) + "\n")
    log.info("reported %s into %s", root, out)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m benchmark.cost.recorded", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = p.add_subparsers(dest="command", required=True)
    again = sub.add_parser("rescore", help="score a round again; print each changed score")
    again.add_argument("round", type=Path, help="a folder of runs, or one run's rows file")
    told = sub.add_parser("report", help="a row per turn (CSV, JSON lines) and a summary")
    told.add_argument("round", type=Path, help="a folder of runs, or one run's rows file")
    told.add_argument("name", help="the round's name: the report goes to results/<name>/")
    told.add_argument("--out", type=Path, help="the folder to write into instead")
    told.add_argument("--rescored", action="store_true", help="each score this checkout gives")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "report":
            report(args.round, args.out or RESULTS / args.name, now=args.rescored)
            return 0
        said = flips(rescored(args.round))
    except RecordingError as exc:
        log.error("%s", exc)
        return 2
    sys.stdout.write(said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
