"""What every stage shares: the spend ledger with its hard cap, the per-run JSONL records, and the
result table (job log and ``$GITHUB_STEP_SUMMARY``).

Spend: every model reply the harness accounts (``trellis.harness.budget.account``, the one path
every adapter's usage takes: LangChain's callback, Claude Code's and Kimi Code's reports, the
OpenAI Agents SDK's) is priced with the repository's own table, ``benchmark.cost.prices``
(``claude-haiku-5-5``: $0.10 input, $0.01 cache read, $0.125 cache write (5 min), $0.20 cache
write (1 h), $0.50 output per million tokens; a request whose prompt is over 100,000 tokens on
the long card, five times that). Source: the table's own note, Anthropic's pricing page read
2026-10-21 / 2026-12-06. Those prices were not re-read for this script (no network here).

The cap: a run is not started once what was spent plus the dearest run so far reaches the cap,
so the last run started cannot carry the total far past it. The model is fixed: ``MODEL``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

MODEL: Final = "claude-haiku-5-5"
#: what is never printed: a key, or a value given as one
SECRET: Final = re.compile(
    r"sk-ant-[A-Za-z0-9_\-]+|(?i:(?:api[_-]?key|x-api-key|authorization)[\"']?\s*[:=]\s*[\"']?(?:bearer\s+)?)[^\s\"',]+"
)
#: how many runs the Details section shows in full, and the most JSONL printed to the log
DETAILS: Final = 60
JSONL_IN_LOG: Final = 300_000


def redacted(text: str) -> str:
    return SECRET.sub("[redacted]", text)


#: the model API's retries this process made (the SDKs' own, which honour retry-after: 429 rate
#: limits, 529 overloaded, 5xx), as their clients log them
RATE: dict[str, float] = {"retries": 0, "wait": 0.0}
#: a run that ended on a rate limit after those retries
RATE_LIMITED: Final = re.compile(r"\b429\b|\b529\b|rate[_ ]?limit|overloaded", re.I)

#: the model API refusing the account itself (its credit or its spend limit), as each client words
#: it: Anthropic's own message, Claude Code's, the API's error type. No run can work after it
BILLING: Final = re.compile(
    r"credit balance is too low|reached your specified API usage limits|\bbilling_error\b", re.I
)
#: the file a stage leaves when it stopped on that (run.sh stops the job on it)
VOID: Final = "HAIKU_VOID"
#: such refusals in the harness's own log ("run ... failed: ...", every adapter's) since the last
#: record: a row keeps a run's last error, not each sub-agent's or earlier turn's
REFUSED: list[str] = []


def _watch_refusals() -> None:
    import logging

    def seen(record: logging.LogRecord) -> bool:
        said = record.getMessage() + (f" {record.exc_info[1]}" if record.exc_info else "")
        REFUSED.extend(m.group(0) for m in [BILLING.search(said)] if m)
        return True  # a filter, not a handler: the log goes where it went

    for name in ("trellis.run", "trellis.harness"):  # the pipeline's log, and the rest's
        logging.getLogger(name).addFilter(seen)


def _count_retries() -> None:
    import logging

    class Counted(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            m = re.match(r"Retrying request to \S+ in ([0-9.]+) seconds", record.getMessage())
            if m:
                RATE["retries"] += 1
                RATE["wait"] += float(m.group(1))

    for name in ("anthropic._base_client", "openai._base_client"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(Counted())


@dataclass
class Ledger:
    stage: str
    cap: float
    out: Path
    usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    dearest: float = 0.0
    calls: int = 0
    stopped: str = ""
    records: list[dict[str, Any]] = field(default_factory=list)
    #: runs a billing refusal cut: in the records file (``void``), in no table and no count
    voids: list[dict[str, Any]] = field(default_factory=list)
    reported: bool = False
    #: seconds to wait before the next run after one ended on a rate limit (doubling, bounded)
    backoff: float = 0.0

    def __post_init__(self) -> None:
        from benchmark.cost import prices
        from trellis.harness import budget

        self.isolation = Isolation(keep=[self.out])
        _count_retries()
        _watch_refusals()
        self.rate_mark = dict(RATE)

        self.price = prices.PRICES[MODEL]
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = self.out / f"{self.stage}.jsonl"
        self.path.write_text("")
        original = budget.account
        ledger = self

        def account(runtime: Any, **kw: Any) -> None:
            original(runtime, **kw)
            ledger.add(kw)

        budget.account = account  # type: ignore[assignment]

    def add(self, kw: dict[str, Any]) -> None:
        from benchmark.cost import prices

        tin, tout = int(kw.get("input_tokens") or 0), int(kw.get("output_tokens") or 0)
        calls = max(int(kw.get("calls", 1) or 1), 1)
        # the largest request of the run so far (input tokens a call): how near the window it came
        self.peak = max(getattr(self, "peak", 0), int(tin / calls))
        card = self.price.card(tin / calls)
        self.calls += calls
        self.tokens_in += tin
        self.tokens_out += tout
        self.usd += prices.dollars(
            card,
            input_tokens=tin,
            output_tokens=tout,
            cached=int(kw.get("cached") or 0),
            written=int(kw.get("written") or 0),
            written_1h=int(kw.get("written_1h") or 0),
        )

    def may_start(self, estimate: float | None = None) -> bool:
        """Whether one more run fits under the cap, estimated at the dearest run so far, or at
        ``estimate`` where the caller gives one (its own estimate for the run's kind). Before a
        run starts, what earlier runs left is removed (:class:`Isolation`)."""
        self.isolation.clean()
        if self.backoff:
            print(f"rate limit: waiting {self.backoff:.0f} s before the next run", flush=True)
            time.sleep(self.backoff)
        guess = self.dearest if estimate is None else estimate
        if self.usd + guess >= self.cap:
            self.stopped = (
                f"cap ${self.cap:.6g} reached: spent ${self.usd:.6f}, next run estimated "
                f"${guess:.6f}; no further run started"
            )
            print(self.stopped, flush=True)
            return False
        return True

    def mark(self) -> tuple[float, int, int, float, int]:
        self.rate_mark = dict(RATE)
        self.peak = 0
        return self.usd, self.tokens_in, self.tokens_out, time.monotonic(), self.calls

    def record(self, mark: tuple[float, int, int, float, int], *, raw: str = "", **row: Any) -> dict[str, Any]:
        """One run's record, kept. A run the model API refused for billing (said anywhere in the
        row, or in ``raw``: what the row was made of) or in the harness's log (:data:`REFUSED`), is
        VOID, not a failure, and no other starts."""
        usd, tin, tout, began, calls = mark
        spent = self.usd - usd
        self.dearest = max(self.dearest, spent)
        row |= {
            # the code under test: main, or main with handoff/2026-12-20/<name>'s patches (run.sh)
            "code": row.get("code") or os.environ.get("HAIKU_CODE", "main"),
            "tokens_in": self.tokens_in - tin,
            "tokens_out": self.tokens_out - tout,
            "model_calls": self.calls - calls,
            "usd": round(spent, 6),
            "seconds": round(time.monotonic() - began, 1),
        }
        if "openai" in str(row.get("adapter", "")):  # the turn limit the run was given
            row.setdefault("max_turns", os.environ.get("HAIKU_MAX_TURNS", "the SDK's own (10)"))
        row.setdefault("peak_request_tokens", int(getattr(self, "peak", 0)))
        row["rate_retries"] = int(RATE["retries"] - self.rate_mark["retries"])
        row["rate_wait_s"] = round(RATE["wait"] - self.rate_mark["wait"], 1)
        said = f"{row.get('error') or ''} {row.get('failure') or ''}"
        row["rate_limited"] = bool(RATE_LIMITED.search(said))
        # the next run waits after a rate limit the SDKs' own retries did not ride out
        self.backoff = min(240.0, max(30.0, self.backoff * 2)) if row["rate_limited"] else 0.0
        found = BILLING.search(json.dumps(row, default=str) + raw)
        refused = found.group(0) if found else next(iter(REFUSED), "")
        REFUSED.clear()
        if refused:
            row["void"] = refused
            row["failure"] = f"VOID (the model API refused the account: {refused}), was: {row.get('failure') or 'pass'}"
            self.stopped = f"billing: the model API said {refused!r}; no further run started"
            if marker := os.environ.get(VOID):
                Path(marker).write_text(f"{self.stage}: {self.stopped}\n")
        (self.voids if refused else self.records).append(row)
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        brief = {k: row[k] for k in ("case", "adapter", "variant", "outcome", "usd") if k in row}
        print(f"run {len(self.records) + len(self.voids)}: {json.dumps(brief)} {row.get('failure') or ''}", flush=True)
        return row

    def report(self, title: str, columns: list[str], rows: list[list[Any]], notes: list[str]) -> str:
        """The result table as Markdown: printed, written beside the records and appended to the
        job's summary."""
        lines = [f"## {title}", ""]
        lines += ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        lines += ["", f"Spent ${self.usd:.4f} of the ${self.cap:g} cap "
                  f"({self.tokens_in:,} tokens in, {self.tokens_out:,} out, "
                  f"{len(self.records)} runs; prices: benchmark/cost/prices.py, {MODEL})."]  # fmt: skip
        hit = sum(1 for r in self.records if r.get("rate_limited"))
        lines.append(f"Model API retries (the SDKs' own: 429/529/5xx): "
                     f"{sum(r.get('rate_retries', 0) for r in self.records)}, waiting "
                     f"{sum(r.get('rate_wait_s', 0) for r in self.records):.0f} s; runs that ended on a "
                     f"rate limit: {hit} (each followed by a wait before the next run).")  # fmt: skip
        if self.voids:
            cut = ", ".join(f"{r.get('case') or r.get('question')}/{r.get('adapter')}" for r in self.voids)
            lines.append(f"**VOID (billing refusal; in no count above):** {len(self.voids)} runs: {cut}")
        if self.stopped:
            lines.append(f"**Stopped early:** {self.stopped}")
        lines += [f"- {n}" for n in notes]
        text = "\n".join(lines) + "\n"
        print(redacted(text), flush=True)
        md = self.out / f"{self.stage}.md"
        md.write_text((md.read_text() + "\n" if self.reported else "") + text)
        self.reported = True
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a") as f:
                f.write(redacted(text))
        return text

    def details(self) -> None:
        """For the job log (the artifact may be out of reach): a block for each run that did not
        fully pass (``failure`` set), the first :data:`DETAILS` of them, then the records file
        whole in a collapsed group when it is small enough."""
        failed = [r for r in self.records if r.get("failure")]
        print(f"\n## Details: {len(failed)} of {len(self.records)} runs not a full pass"
              + (f"; {len(self.voids)} VOID" if self.voids else ""), flush=True)  # fmt: skip
        failed = [*self.voids, *failed]
        for i, r in enumerate(failed[:DETAILS], 1):
            print(redacted(block(i, r)), flush=True)
        if len(failed) > DETAILS:
            print(f"... and {len(failed) - DETAILS} more (all in {self.path.name})", flush=True)
        size = self.path.stat().st_size if self.path.exists() else 0
        if 0 < size <= JSONL_IN_LOG:
            print(f"::group::{self.path.name} ({size:,} bytes)", flush=True)
            print(redacted(self.path.read_text()), flush=True)
            print("::endgroup::", flush=True)
        elif size:
            print(f"{self.path.name} is {size:,} bytes: not printed (over {JSONL_IN_LOG:,})")


class Isolation:
    """A run must not see what earlier runs of the stage left: a host shell can read the
    whole machine (``find /``). In Actions (``GITHUB_ACTIONS=true``, or ``HAIKU_CLEAN=1``), the
    files under the temporary folder and the home folder that were not there when the stage
    started are removed before each run: earlier runs' reports, scripts, file stores and work
    folders. Left alone: the harness's process caches (`trellis-*` but `trellis-runs` in the temporary folder), hidden folders of the home folder (the CLIs' own state, caches,
    tools), the checkouts and the runner's work folders (``keep``, ``GITHUB_WORKSPACE``,
    ``RUNNER_*``, ``~/work``), this stage's output, the venv; folders themselves are kept
    (emptied). ``HAIKU_CLEAN_ROOTS`` (paths, ``:``-separated) replaces the two roots, for a
    rehearsal that must not touch this machine's own temporary folder."""

    def __init__(self, keep: list[Path]) -> None:
        self.on = os.environ.get("GITHUB_ACTIONS") == "true" or os.environ.get("HAIKU_CLEAN") == "1"
        given = os.environ.get("HAIKU_CLEAN_ROOTS")
        self.roots = ([Path(p) for p in given.split(":") if p] if given else
                      [Path(tempfile.gettempdir()), Path.home()])  # fmt: skip
        env = [os.environ.get(k) for k in ("GITHUB_WORKSPACE", "RUNNER_WORKSPACE", "RUNNER_TEMP",
                                            "RUNNER_TOOL_CACHE")]  # fmt: skip
        self.keep = [p.resolve() for p in (*keep, Path.cwd(), Path(__file__).parent,
                                           Path(sys.prefix), Path.home() / "work",
                                           *(Path(e) for e in env if e)) if p]  # fmt: skip
        self.before = self._files() if self.on else set()

    def _kept(self, path: Path) -> bool:
        # the harness's own process caches in the temporary folder (``trellis-typed-*``: the
        # typed tables query_result reads; any ``trellis-*`` but the runs' folders) are its
        # process's, not a run's leftovers: removed, a later query of the same text fails
        if path.parent in self.roots and path.name.startswith("trellis-") and path.name != "trellis-runs":
            return True
        return any(path == k or k in path.parents or path in k.parents for k in self.keep)

    def _files(self) -> set[str]:
        found: set[str] = set()
        for root in self.roots:
            for here, dirs, files in os.walk(root):
                base = Path(here)
                dirs[:] = [d for d in dirs if not self._kept(base / d)
                           and not (base == Path.home() and d.startswith("."))]  # fmt: skip
                found |= {str(base / f) for f in files if not self._kept(base / f)}
        return found

    def clean(self) -> None:
        if not self.on:
            return
        left = sorted(self._files() - self.before)
        for path in left:
            try:
                os.unlink(path)
            except OSError:
                pass
        if left:
            shown = ", ".join(left[:5]) + (f" and {len(left) - 5} more" if len(left) > 5 else "")
            print(f"isolation: removed {len(left)} files earlier runs left: {shown}", flush=True)


def block(i: int, r: dict[str, Any]) -> str:
    """One run that did not fully pass, compactly: what it was, how it ended, its calls, its
    files, the notes about outputs/, the skill, the model calls, the reply."""
    cut = lambda v, n: str(v)[:n]  # noqa: E731
    head = " ".join(f"{k}={r[k]}" for k in ("adapter", "case", "question", "variant", "results",
                                             "size", "outcome", "kind") if r.get(k) is not None)  # fmt: skip
    out = [f"--- {i}. {head}", f"failure: {r.get('failure')}"]
    if r.get("error"):
        out.append(f"error: {cut(r['error'], 600)}")
    for c in r.get("calls") or []:
        out.append(f"  call {c['tool']} {cut(c['args'], 200)} -> {cut(c['result'], 200)}")
    if not r.get("calls"):
        for key in ("tools_called", "tools", "decided", "recorded"):
            if r.get(key):
                out.append(f"  {key}: {cut(r[key], 400)}")
    for key in ("writers", "html_written_in_run_folders", "files_announced", "outputs_notes",
                "shell_offered", "skill_opened", "skill_tools_offered", "readers_offered",
                "offered_first", "prompt_skills", "prompt_outputs", "asked", "how", "ui_failed",
                "ui_other_results", "own", "harness", "stream_warnings", "request_chars",
                "last_request", "notes", "file_lines", "tools_after", "window_said", "problems", "runner", "asked_in_reply", "open_question", "first_failed_command", "kpi_found",
                "user_got", "per_turn", "left_out", "followed"):  # fmt: skip
        if r.get(key) not in (None, [], ""):
            out.append(f"  {key}: {cut(json.dumps(r[key], default=str), 4000 if key == 'per_turn' else 600)}")
    out.append(f"  model_calls={r.get('model_calls')} tokens={r.get('tokens_in')}/"
               f"{r.get('tokens_out')} usd={r.get('usd')} seconds={r.get('seconds')}")  # fmt: skip
    said = r.get("reply") if r.get("reply") is not None else r.get("answer")
    if said:  # whole enough to audit a class read from the reply's words
        audited = r.get("class") in ("SILENT-LOSS", "HARNESS-WARNED", "TOLD-TRUTHFULLY-NOT-DELIVERED")
        out.append(f"  reply: {cut(said, 1500 if audited else 400)}")
    return "\n".join(out)


def count(rows: list[dict[str, Any]], key: str) -> str:
    """``n/m``: of the ``m`` rows where ``key`` was checked (not ``None``), ``n`` true."""
    checked = [r for r in rows if r.get(key) is not None]
    return f"{sum(1 for r in checked if r[key] is True)}/{len(checked)}"


def results_mode(results: str) -> dict[str, Any]:
    """The one place a run's results mode becomes arguments (``h.wrap`` or ``agent.run``): "on"
    the harness's default, "off" ``without={"results"}``. The one function to change when the
    harness decides results by an automatic rule instead."""
    return {"without": {"results"}} if results == "off" else {}


def outcome_of(last: dict[str, Any]) -> str:
    """A run's outcome as the UI's stream ends it: its RUN_FINISHED outcome, "partial" where the
    run was cut by its budget (a framework's turn limit: the protocol says success and the
    harness says partial beside it, ``metadata.trellis.outcome``), else "error"."""
    if last.get("type") != "RUN_FINISHED":
        return "error"
    kind = (last.get("outcome") or {}).get("type", "?")
    if kind == "success" and ((last.get("metadata") or {}).get("trellis") or {}).get("outcome") == "partial":
        return "partial"
    return kind


def cli_stderr(line: str) -> None:
    """A CLI's stderr line in the job log, cut short; a line that looks like it holds a key is
    not shown."""
    if "sk-ant" not in line and "api_key" not in line.lower():
        print(f"cli: {line[:300]}", flush=True)


def dry() -> bool:
    return os.environ.get("DRY") == "1"


def need_key() -> None:
    """A paid run refuses to start without the key, and is routed as the earlier paid rounds
    were (common.sh route_env): the ``LLM_*`` route to Anthropic's own API, and Claude Code with
    the one model in every slot (its background and sub-agent calls too) and no other traffic.
    The key is only copied between variables of this process, never printed."""
    if dry():
        return
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set (and DRY=1 is not set)")
    os.environ["LLM_BASE_URL"] = "https://api.anthropic.com/v1"
    os.environ["LLM_API_KEY"] = key
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                 "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL"):  # fmt: skip
        os.environ[name] = MODEL
    for name in ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "DISABLE_TELEMETRY",
                 "DISABLE_AUTOUPDATER", "DISABLE_ERROR_REPORTING"):  # fmt: skip
        os.environ[name] = "1"
