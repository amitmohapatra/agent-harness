"""A round's recorded runs read back and scored again, offline: no model, no network.

A run is the files ``python -m benchmark.cost.complex --out <stem>`` (or ``.schedules``)
writes: ``<stem>.jsonl`` (a row per case), ``<stem>.json`` (the report: its suite) and, for the
``complex`` suite, ``<stem>.requests.jsonl`` (every captured request; gzipped as
``<stem>.requests.jsonl.gz`` will do). A round is a folder of runs, at any depth.

Each ``complex`` row keeps every input its turns were scored on besides its requests: what each
conversation was told (``told``), each kept file's bytes (``kept``) and ``scored_with`` — so
:func:`rescored` scores every turn again with this checkout's cases and scorer
(:func:`benchmark.cost.complex.turn_score`, the one the live run calls), and a ``schedules``
row keeps its chat (``chat``), which its case's check reads again. A row recorded before the
runs kept these is refused, as is a line that is no JSON object: :class:`RecordingError`, with
its file and line, never skipped. Every file is read a line at a time; a case's requests are
joined to its row as the two files are read, both in the order the run wrote them.

    python -m benchmark.cost.recorded rescore ROUND
"""

from __future__ import annotations

import argparse
import base64
import binascii
import collections
import gzip
import json
import logging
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
        return self.rows.parent.name if self.rows.stem == "run" else self.rows.stem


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


def runs(root: Path) -> list[Run]:
    """The runs under ``root`` (a run's rows file, or a folder of them at any depth), in path
    order: each rows file with its report beside it; a report that is unreadable or of a
    suite not read back is a :class:`RecordingError`."""
    if root.is_file():
        found = [root]
    else:
        found = sorted(
            p for p in root.rglob("*.jsonl") if not p.name.endswith((".requests.jsonl",
                                                                      ".replaced.jsonl"))
        )  # fmt: skip
    if not found:
        raise RecordingError(root, 0, "no run's rows (<stem>.jsonl) here")
    out = []
    for rows in found:
        report_path = rows.with_suffix(".json")
        try:
            report = json.loads(report_path.read_text())
        except FileNotFoundError as exc:
            raise RecordingError(report_path, 0, "no report beside the run's rows") from exc
        except json.JSONDecodeError as exc:
            raise RecordingError(report_path, exc.lineno, f"not JSON: {exc.msg}") from exc
        if report.get("suite") not in SUITES:
            raise RecordingError(report_path, 0, f"suite {report.get('suite')!r}, not {SUITES}")
        asked = [Path(f"{rows.with_suffix('')}.requests.jsonl{z}") for z in ("", ".gz")]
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
    for n, row, requests in with_requests(run):
        if row.get("not_applicable"):
            continue
        case = cases.get(row["case"])
        if case is None:
            raise RecordingError(run.rows, n, f"case {row['case']} is not in this checkout")
        try:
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


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m benchmark.cost.recorded", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = p.add_subparsers(dest="command", required=True)
    again = sub.add_parser("rescore", help="score a round again; print each changed score")
    again.add_argument("round", type=Path, help="a folder of runs, or one run's rows file")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        said = flips(rescored(args.round))
    except RecordingError as exc:
        log.error("%s", exc)
        return 2
    sys.stdout.write(said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
