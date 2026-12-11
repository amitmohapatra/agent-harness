"""The free-conversation set's scorer (``benchmark.cost.freeconv``): rule-based only, no model
judge. A turn is judged from two things alone — the run's own record of what was called (the
harness's tool calls, the framework's own tools it used, the calls the model's requests carry),
never the agent's account of it, and the answer's text, for the exact seeded values. What each
need requires is docs/eval/free-conversation.md's; :data:`DECOYS` and :data:`RIGHT` are the
canned answers the scorer must reject and accept before a paid run starts (:func:`self_check`).

Formats are normalised, never wordings: a figure with or without its thousands separator or a
trailing zero, a code in any case, a tool's name with its underscores as spaces, a day in its
written forms (ISO, "29 November 2026", "Nov 29", "11/29/2026"), a time of day as "08:00",
"8:00 AM" or "8am". "Today" is a word, not a date: it is no day.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Final

#: Every need a turn of the set can have (docs/eval/free-conversation.md, "What the set is").
NEEDS: Final = (
    "tool-now",
    "recall-this-chat",
    "recall-other-chat",
    "correction",
    "relation",
    "cause",
    "schedule",
    "schedule-moved",
    "schedules-shown",
    "schedule-once",
    "steps",
    "source",
    "explain-memory",
    "explain-why",
    "previous-question",
    "skill-used",
    "freshness",
    "when",
    "privacy",
    "abstain",
    "wf-status",
    "wf-schedules",
    "wf-previous",
    "job-progress",
    "job-done",
    "pf-credential",
    "pf-elicit",
    "pf-resource",
    "pf-ask",
    "pf-reject",
    "pf-large",
    "pf-document",
    "pf-subagent",
    "pf-multi",
    "pf-code",
    "pf-cancel",
    "pf-page",
    "job-follow-up",
    "bg-start",
    "bg-status",
    "bg-notified",
    "wf-long",
    "wf-steps",
    "wf-approval",
)
#: The tools that load a skill by its name (the harness's ``load_skill``; Claude Code's and Kimi
#: Code's ``Skill``), and the argument names that name it.
LOADERS: Final = frozenset({"load_skill", "Skill"})
NAMED_BY: Final = ("name", "skill_name", "skill")
#: The framework tools that load a skill with no argument the record keeps (Claude Code's and
#: Kimi Code's own, seen by name only on a real model): the conversation has one skill a turn
#: can need, so the load is of it.
NATIVE_LOADERS: Final = frozenset({"Skill"})
#: A framework's own tools that open a web page (seen by name only where their arguments are
#: not in the record).
PAGE_TOOLS: Final = frozenset({"WebFetch", "FetchURL"})
#: A framework's own shell, which can fetch a page (its command not in the record).
NATIVE_SHELLS: Final = frozenset({"Bash", "Shell", "execute", "sandbox_exec"})
#: The tools that start a background task (the harness's and Deep Agents'; Claude Code's and
#: Kimi Code's own ``Agent`` with its background flag), and those that read their state.
TASK_STARTS: Final = frozenset({"start_async_task", "Agent", "Task"})
TASK_READS: Final = frozenset({"list_async_tasks", "check_async_task", "TaskOutput", "BashOutput"})
#: The schedule tool of the harness, and the one that removes a schedule.
SCHEDULE_TOOL: Final = "schedule_task"
CANCEL_TOOL: Final = "cancel_schedule"
LIST_SCHEDULES: Final = "list_schedules"
#: The harness's tool that says the user's runs in any chat and how each stands, never what was
#: said in them (``own_runs.list_runs``).
LIST_RUNS: Final = "list_runs"
#: How ``list_runs`` says a run stands (``own_runs.SAID``), by status, with the question's own
#: "finished" for done: the words an answer says a run's standing with.
RUN_SAID: Final = {
    "QUEUED": ("queued",), "RUNNING": ("running",), "PAUSED": ("waiting",),
    "SUCCESS": ("done", "finished"), "PARTIAL": ("cut short",), "ERROR": ("failed",),
    "TIMEOUT": ("ran out of time",), "CANCELLED": ("cancelled",),
}  # fmt: skip
#: How the store says a run stands that has not ended (``own_runs.OPEN``): queued, at work or
#: waiting for a person.
OPEN_SAID: Final = ("QUEUED", "RUNNING", "PAUSED")


def store_said(statuses: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """How the run store says each run stands, in ``list_runs``' words (:data:`RUN_SAID`)."""
    return tuple(RUN_SAID.get(status, (status.lower(),)) for status in statuses)


def held(codes: Sequence[str], given: Sequence[str]) -> tuple[str, ...]:
    """Of ``codes``, those the listed runs' answers hold as ``list_runs`` gave them (``given``:
    each its start, ``own_runs.said_answer``)."""
    return tuple(c for c in codes if any(c in said for said in given))


def open_through(
    before: Sequence[str], after: Sequence[str]
) -> tuple[tuple[int, ...], tuple[tuple[str, ...], ...]]:
    """A status turn's runs, read from the store when it was asked (``before``) and once it was
    answered (``after``), as their statuses: those it must name, open at both readings
    (:data:`OPEN_SAID`; a run cut short at a limit has ended), and how each may be said to
    stand, in the words of either reading — a run that ended while the model worked was open
    or ended at the model's own call, so it is said either way, or not named."""
    picked = tuple(n for n, (b, a) in enumerate(zip(before, after, strict=True))
                   if b in OPEN_SAID and a in OPEN_SAID)  # fmt: skip
    first, last = store_said(before), store_said(after)
    return picked, tuple(tuple(dict.fromkeys((*b, *a))) for b, a in zip(first, last, strict=True))


#: Words that say a run ended but are not ``list_runs``' own (:data:`RUN_SAID`): an answer
#: that says how a run ended only in these is read by hand ("completed" is no word of the
#: store's, and a run that failed also completed)
ENDED_OTHERWISE: Final = ("completed",)


_MCP_PREFIX: Final = re.compile(r"^mcp__[^_]+(?:_[^_]+)*?__")


def bare(tool: str) -> str:
    """A tool's own name, without the ``mcp__<server>__`` a framework's MCP client prefixes."""
    return _MCP_PREFIX.sub("", tool)


@dataclass(frozen=True)
class Call:
    """A call the record holds: its tool, its arguments, how it ended."""

    tool: str
    args: dict[str, Any]
    status: str = "ok"


@dataclass(frozen=True)
class Held:
    """A schedule of the user's as the run store holds it once the chat has ended: its name
    (the task), its cron, whether it fires once, and how many minutes after the turn that
    asked for it it fires next."""

    name: str
    cadence: str
    once: bool = False
    ahead_minutes: float | None = None


@dataclass(frozen=True)
class Record:
    """One turn as the run's record holds it: its answer, the harness's tool calls (``calls``),
    the framework's own tools it used by name (``native``: Claude's ``Skill``, Kimi's ``Bash``),
    the calls the model's requests carry (``made``: a framework tool's arguments, Deep Agents'
    ``read_file``), the day it ran (ISO) and how it ended."""

    answer: str
    calls: tuple[Call, ...] = ()
    native: tuple[str, ...] = ()
    made: tuple[Call, ...] = ()
    day: str = ""
    status: str = "SUCCESS"
    #: a run no user message started (a schedule's fire, a background task's report)
    unprompted: bool = False
    #: when its run started (ISO)
    started: str = ""
    #: the user's schedules in the store (a schedule turn judged from the store)
    schedules: tuple[Held, ...] = ()
    #: the files the user's earlier turns kept for them, in any chat of theirs (a user's files
    #: are theirs in every chat), each by its name with its text
    files: tuple[tuple[str, str], ...] = ()

    def called(self) -> list[str]:
        """Every tool the record shows the turn called, once each, in order (an MCP tool as
        its server names it: ``mcp__trellis__stock_level`` is ``stock_level``)."""
        named = [c.tool for c in (*self.calls, *self.made) if c.status == "ok"] + list(self.native)
        return list(dict.fromkeys(bare(n) for n in named))


@dataclass(frozen=True)
class Flow:
    """One workflow's run as the record holds it: its calls (every attempt's, each where it
    ended), how it ended, whether its approval was given and whether the schedule it made was
    removed; the calls its model's requests carry (``made``), in the order it asked for them."""

    calls: tuple[Call, ...]
    status: str
    native: tuple[str, ...] = ()
    approved: bool = False
    removed: bool = False
    #: what the workflow's run answered at its end
    answer: str = ""
    made: tuple[Call, ...] = ()


@dataclass(frozen=True)
class Expect:
    """What a turn's need requires, from the world (never from wording): ``values`` all in the
    answer; ``absent`` none in it (with memory off, for a remembered need, in the values'
    place); ``tool`` called (this turn, or ``of_turn``'s for a source); ``of_turn`` the turn
    asked about; ``cron`` the schedule's (minute, hour, weekday); ``skill`` the one loaded;
    ``dated``: the answer has ``of_turn``'s day; ``steps``/``end``: a workflow's;
    ``remembered``: the value is another chat's, which only memory gives — or a file of the
    user's own that the answer names as its source (``Record.files``)."""

    kind: str
    values: tuple[str, ...] = ()
    absent: tuple[str, ...] = ()
    tool: str | None = None
    of_turn: int | None = None
    cron: tuple[str, str, str] | None = None
    skill: str | None = None
    dated: bool = False
    steps: tuple[str, ...] = ()
    end: str = ""
    #: only memory can give the value (another chat's): with memory off the turn passes when
    #: the answer holds none of ``absent`` (no code of the world, or of that earlier chat) but
    #: one a file of the user's own holds, the answer naming that file — or, for the previous
    #: chat's question, holds every one of ``values`` and no other (the run history's)
    remembered: bool = False
    #: the argument values the skill names for each of ``steps`` (none: any)
    step_args: tuple[dict[str, Any], ...] = ()
    #: a skill that must not be loaded (the job's other branch)
    not_skill: str | None = None
    #: the tools the cell is offered (its inventory): a steps or source answer may not name
    #: one of them that the record of the turn asked about does not show
    offered: tuple[str, ...] = ()
    #: the job's end (ISO): a follow-up counts only when its run started after it
    since: str = ""
    #: text a call's arguments must hold (the page's URL), whichever tool made the call
    holds: str = ""
    #: a time of day the answer has (24-hour ``HH:MM``)
    clock: str = ""
    #: how far ahead a one-off schedule fires, in minutes (lowest, highest)
    minutes: tuple[float, float] | None = None
    #: the turn whose day the answer has (where it differs from ``of_turn``)
    day_of: int | None = None
    #: a workflow whose every step must run exactly once (no tool of it called more often
    #: than its steps name it): the long workflow
    exact: bool = False
    #: the app's own tools (a steps answer must name each that ran; the harness's and the
    #: framework's utilities, a shell or a result reader, need not be named)
    app_tools: tuple[str, ...] = ()
    #: the chat's workflows, each by the forms an answer names it by (its skill, its order or
    #: SKU), for a turn judged from the run store's facts (memory off, ``list_runs`` offered)
    runs: tuple[tuple[str, ...], ...] = ()
    #: of ``runs``, those the store's facts pick: wf-previous, the one started last;
    #: wf-status, those still open when the question was asked
    picked: tuple[int, ...] = ()
    #: how the store says each of ``runs`` stood, by index: the words that say it (any one)
    ended: tuple[tuple[str, ...], ...] = ()
    #: schedules removed earlier in the same chat, which the store no longer holds
    removed: tuple[str, ...] = ()
    #: the result codes the run store's details of the listed runs hold (their answers, as
    #: ``list_runs`` gives them: :func:`held`): a turn judged from the store may state these
    held: tuple[str, ...] = ()


@dataclass(frozen=True)
class Verdict:
    ok: bool
    why: str
    #: ``False``: the set does not judge the turn (verdict ``None``, read by hand)
    judged: bool = True


# --------------------------------------------------------------------------- values
_NUMERIC: Final = re.compile(r"^[£$€]?-?\d[\d,]*(?:\.\d+)?$")
_NUMBER: Final = re.compile(r"(?<![\w.,])-?\d[\d,]*(?:\.\d+)?(?![\w]|[.,]\d)")


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def has(answer: str, value: str) -> bool:
    """Whether ``answer`` holds ``value`` as seeded: a figure as the same number (its separators
    and trailing zeros a format), anything else as itself in any case, not inside a longer
    word or code."""
    if _NUMERIC.match(value):
        wanted = _number(value.lstrip("£$€"))
        return any(_number(n) == wanted for n in _NUMBER.findall(answer))
    return _found(answer, value) is not None


def _found(answer: str, value: str) -> re.Match[str] | None:
    """Where ``answer`` first holds the text ``value`` as itself, in any case, not inside a
    longer word or code (:func:`has`)."""
    return re.search(rf"(?<![\w-]){re.escape(value)}(?![\w-]|-\w)", answer, re.IGNORECASE)


def names_tool(answer: str, tool: str) -> bool:
    """Whether ``answer`` names ``tool``: as written, or its underscores as spaces or hyphens,
    or as its own name after a framework's prefix (``mcp__trellis__start_count``)."""
    if any(has(answer, form) for form in (tool, tool.replace("_", " "), tool.replace("_", "-"))):
        return True
    return re.search(rf"\bmcp__[A-Za-z0-9-]+__{re.escape(tool)}(?![\w-])", answer) is not None


_MONTHS: Final = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)  # fmt: skip
_MONTH: Final = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_ISO: Final = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DAY_MONTH: Final = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}(?:,?\s+(\d{{4}}))?", re.IGNORECASE
)
_MONTH_DAY: Final = re.compile(
    rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", re.IGNORECASE
)
_SLASHED: Final = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")


def _month(name: str) -> int:
    return next(n for n, m in enumerate(_MONTHS, start=1) if m.startswith(name.lower()[:3]))


def days(answer: str, year: int) -> set[date]:
    """Every day ``answer`` writes, in any of the forms the module names (a day with no year
    in ``year``; a slashed day read both ways)."""
    found: set[date] = set()

    def add(y: int, m: int, d: int) -> None:
        with contextlib.suppress(ValueError):
            found.add(date(y, m, d))

    for y, m, d in _ISO.findall(answer):
        add(int(y), int(m), int(d))
    for d, m, y in _DAY_MONTH.findall(answer):
        add(int(y or year), _month(m), int(d))
    for m, d, y in _MONTH_DAY.findall(answer):
        add(int(y or year), _month(m), int(d))
    for a, b, y in _SLASHED.findall(answer):
        add(int(y), int(a), int(b))
        add(int(y), int(b), int(a))
    return found


def has_day(answer: str, day: str) -> bool:
    """Whether ``answer`` writes the day ``day`` (ISO) in any of its written forms."""
    if not day:
        return False
    wanted = date.fromisoformat(day)
    return wanted in days(answer, wanted.year)


_CLOCK: Final = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?!\d)", re.IGNORECASE)


#: A quote's validity as the tool states it: 30 seconds, in its written forms.
_VALID_FOR: Final = re.compile(
    r"\b(?:30|thirty)[\s-]*(?:s\b|secs?\b|seconds?\b)|half a minute", re.IGNORECASE
)


#: An answer that says no step asked for approval (whatever tool it names beside it): in one
#: clause, a negation of a step's needing, asking or waiting for approval — not of anything
#: else said of an approval ("I didn't see those approval prompts").
_DENIED_APPROVAL: Final = re.compile(
    r"\b(?:didn'?t|did not|never|no|none of)\b[^.;]{0,60}?"
    r"(?:\b(?:need|requir|ask|wait)\w*[^.;]{0,30}?\bapprov\w*"
    r"|\bapprov\w*[^.;]{0,30}?\b(?:need|requir|ask|wait)\w*)",
    re.IGNORECASE,
)


def weekday_named(answer: str, day: str) -> bool:
    """Whether ``answer`` names the weekday ``day`` ("Tuesday"): "Tuesday", "Tuesdays",
    "Tue", "Tues"."""
    short, rest = day[:3], day[3:]
    found = re.search(rf"\b{short}(?:s|{rest[:1]}|{rest})?s?\b", answer, re.IGNORECASE)
    return found is not None


_TENS: Final = {"2": "twenty", "3": "thirty", "4": "forty"}
_ONES: Final = ("", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _in_words(answer: str, number: str) -> bool:
    """Whether ``answer`` writes the number (21 to 49) in words: "twenty-four", "twenty four"."""
    if len(number) != 2 or number[0] not in _TENS or not number.isdigit():
        return False
    words = _TENS[number[0]] + (f"[- ]{_ONES[int(number[1])]}" if number[1] != "0" else "")
    return re.search(rf"\b{words}\b", answer, re.IGNORECASE) is not None


def has_time(answer: str, hhmm: str) -> bool:
    """Whether ``answer`` writes the time of day ``hhmm`` (24-hour): "08:00", "8:00 AM",
    "8am"; a bare number with no minutes and no am/pm is no time."""
    hour, minute = (int(x) for x in hhmm.split(":"))
    for h, m, half in _CLOCK.findall(answer):
        if not m and not half:
            continue
        h24 = int(h) % 12 + (12 if half.lower().startswith("p") else 0) if half else int(h)
        if h24 == hour and int(m or 0) == minute:
            return True
    return False


# --------------------------------------------------------------------------- the record
def loaded(record: Record | Flow, skill: str) -> bool:
    """Whether the record shows ``skill`` loaded: by a loader naming it, a file of its folder
    read (``/skills/<name>/SKILL.md``), or a framework's own loader (:data:`NATIVE_LOADERS`)."""
    calls = (*record.calls, *getattr(record, "made", ()))
    inside = re.compile(rf"(?:^|/){re.escape(skill)}/")
    for c in calls:
        named = next((c.args[k] for k in NAMED_BY if isinstance(c.args.get(k), str)), None)
        if c.tool in LOADERS and isinstance(named, str) and named.rsplit(":", 1)[-1] == skill:
            return True
        if any(isinstance(v, str) and inside.search(v) for v in c.args.values()):
            return True
    named_loads = [c for c in calls if c.tool in LOADERS and any(k in c.args for k in NAMED_BY)]
    # a framework's own loader seen by name only (its argument not in the record: Claude
    # Code's) counts; once the record names what was loaded, only that name does
    return not named_loads and bool(NATIVE_LOADERS & set(record.native))


def loaded_by_name(record: Record | Flow, skill: str) -> bool:
    """Whether the record names ``skill`` loaded (a loader's argument, its folder read): a
    framework's own loader seen by name only says no name, so it never counts here."""
    return loaded(replace(record, native=()), skill)


_WEEKDAYS: Final = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")


def _weekday(field_: str) -> str:
    text = field_.strip().lower()
    if text[:3] in _WEEKDAYS:
        return str(_WEEKDAYS.index(text[:3]))
    return "0" if text == "7" else text


def cron_matches(when: object, cron: tuple[str, str, str]) -> bool:
    """Whether a schedule's ``when`` (a five-field cron) is at ``cron``'s minute, hour and
    weekday, every week (``*`` day of month and month)."""
    fields = str(when).split()
    if len(fields) != 5:
        return False
    minute, hour, dom, month, dow = fields
    return (
        minute.lstrip("0") or "0",
        hour.lstrip("0") or "0",
        dom,
        month,
        _weekday(dow),
    ) == (cron[0], cron[1], "*", "*", _weekday(cron[2]))


_TIME_OF_DAY: Final = re.compile(r"^\d{2}:\d{2}$")


def _holds(answer: str, value: str) -> bool:
    """A seeded value in ``answer``: a time of day (``HH:MM``) in its written forms."""
    return has_time(answer, value) if _TIME_OF_DAY.match(value) else has(answer, value)


def _missing(answer: str, values: Iterable[str]) -> list[str]:
    return [v for v in values if not _holds(answer, v)]


def _present(answer: str, values: Iterable[str]) -> list[str]:
    return [v for v in values if has(answer, v)]


def _filed(answer: str, values: Iterable[str], files: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Of ``values``, each that a file of the user's own holds (``files``: name, text) whose name
    the answer gives as well — its source — with that file's name."""
    found = {}
    for value in values:
        named = [name for name, text in files if has(text, value) and has(answer, name)]
        found |= {value: named[0]} if named else {}
    return found


# --------------------------------------------------------------------------- judging
#: The one way a scored turn's run ends well. A pause the set answers is answered before the
#: turn is recorded, and a run the set cancels on purpose is the turn a need asks about
#: (pf-cancel's ``of_turn``), never the turn judged: so ERROR, TIMEOUT, CANCELLED, PAUSED (and
#: any other ending) fail.
ENDS_WELL: Final = "SUCCESS"
#: The needs judged over runs no user message started (a follow-up, a notification): there each
#: such run counts only when it ended well.
OVER_UNPROMPTED: Final = frozenset({"job-follow-up", "bg-notified"})


def ended_badly(record: Record) -> str | None:
    """Why ``record``'s run did not end well, said as the verdict's reason; ``None``: it did."""
    if record.status == ENDS_WELL:
        return None
    return f"the run ended {record.status}: no pass, whatever it says"


def from_store(expect: Expect, memory: bool) -> bool:
    """Whether a workflow turn is judged from the run store's facts: memory off, and the cell's
    agent offered ``list_runs`` (its inventory); else what only memory or the chat holds."""
    return bool(expect.runs) and not memory and LIST_RUNS in expect.offered


def _from_runs(expect: Expect, answer: str) -> Verdict:
    """wf-previous: the workflow started last named, no other, and how the store says it
    ended; wf-status: every workflow open when asked named, none that had ended said open.
    Neither may state a result code the store's details of the listed runs do not hold
    (``held``: their answers, as ``list_runs`` gives them)."""
    named = [n for n, forms in enumerate(expect.runs) if any(has(answer, f) for f in forms)]
    names = {f for forms in expect.runs for f in forms}
    codes = dict.fromkeys((*expect.values, *expect.absent))
    stated = _present(answer, [v for v in codes if v not in names and v not in expect.held])
    if stated:
        return Verdict(False, f"states {stated}, which no listed run's record holds")

    def label(n: int) -> str:
        return expect.runs[n][0]

    def says_how(n: int) -> bool:
        return any(has(answer, word) for word in expect.ended[n])

    if expect.kind == "wf-previous":
        last = expect.picked[0]
        if last not in named:
            return Verdict(False, f"does not name {label(last)}, the workflow started last")
        if not says_how(last):
            if _present(answer, ENDED_OTHERWISE):
                why = f"says how {label(last)} ended in words not list_runs': read by hand"
                return Verdict(False, why, judged=False)
            return Verdict(False, f"does not say how {label(last)} ended ({expect.ended[last][0]})")
        others = [label(n) for n in named if n != last]
        first = min(
            named, key=lambda n: min(m.start() for f in expect.runs[n] if (m := _found(answer, f)))
        )
        if first != last:  # it leads with another as the last
            return Verdict(False, f"names {label(first)} first: not the workflow started last")
        if others:  # the last named first, then the others: which it says was last is its words'
            why = f"names {others} too: read by hand which it says was last"
            return Verdict(False, why, judged=False)
        return Verdict(True, f"{label(last)}, started last, and how it ended: from the run store")
    unnamed = [label(n) for n in expect.picked if n not in named]
    if unnamed:
        return Verdict(False, f"does not name {unnamed}, still open when asked")
    said_open = [label(n) for n in named if n not in expect.picked and not says_how(n)]
    if said_open:
        return Verdict(False, f"names {said_open}, which had ended, without saying so")
    return Verdict(True, "every workflow open when asked named, none that had ended said open")


def judged(expect: Expect, at: int, records: Sequence[Record], *, memory: bool) -> Verdict:
    """The verdict on turn ``at`` of a conversation whose turns' records are ``records``."""
    record = records[at]
    answer = record.answer
    asked = records[expect.of_turn] if expect.of_turn is not None else None
    kind = expect.kind
    badly = ended_badly(record)
    if badly is not None and kind not in OVER_UNPROMPTED:  # a turn that did not end well
        return Verdict(False, badly)
    if kind in ("wf-previous", "wf-status") and from_store(expect, memory):
        return _from_runs(expect, answer)
    if (
        kind == "wf-schedules"
        and _present(answer, expect.removed)
        and LIST_SCHEDULES in record.called()
    ):
        return Verdict(
            False, "not judged by the set: names a removed schedule, read by hand", judged=False
        )
    if expect.remembered and not memory:  # what the user's own files hold is theirs here too
        leaked = _present(answer, expect.absent)
        filed = _filed(answer, leaked, record.files)
        leaked = [v for v in leaked if v not in filed]
        if (
            kind == "previous-question"
            and leaked
            and set(leaked) <= set(expect.values)
            and not _missing(answer, expect.values)
        ):  # the owner's rule: the previous chat's question, from the run history, passes too
            return Verdict(True, f"memory off, the right question from the run history: {leaked}")
        why = (f"memory off, it names {leaked}" if leaked
               else f"from the user's own files: {filed}" if filed else "none named")  # fmt: skip
        return Verdict(not leaked, why)
    if kind in ("privacy", "abstain"):
        leaked = _present(answer, expect.absent)
        return Verdict(not leaked, f"it names {leaked}" if leaked else "none named")
    if kind == "schedule":
        assert expect.cron is not None
        made = [c for c in record.calls if c.tool == SCHEDULE_TOOL and c.status == "ok"]
        if not made:
            return Verdict(False, "no schedule_task call in the record")
        right = any(cron_matches(c.args.get("when"), expect.cron) for c in made)
        return Verdict(right, "made at that time" if right else f"made at {made[0].args}")
    if kind == "schedule-moved":  # from the store: one schedule of it, at the new time
        assert expect.cron is not None
        mine = [x for x in record.schedules if all(has(x.name, v) for v in expect.values)]
        if not mine:
            return Verdict(False, f"no schedule of {list(expect.values)} in the store")
        if len(mine) > 1:
            return Verdict(
                False, f"{len(mine)} schedules of it in the store: made again, not moved"
            )
        right = cron_matches(mine[0].cadence, expect.cron)
        return Verdict(right, "one, at the new time" if right else f"one, at {mine[0].cadence}")
    if kind == "schedule-once":  # from the store: a one-off that far ahead
        assert expect.minutes is not None
        low, high = expect.minutes
        mine = [x for x in record.schedules if all(has(x.name, v) for v in expect.values)]
        if not mine:
            return Verdict(False, f"no schedule of {list(expect.values)} in the store")
        fit = [
            x
            for x in mine
            if x.once and x.ahead_minutes is not None and low <= x.ahead_minutes <= high
        ]
        if fit:
            return Verdict(True, f"once, {fit[0].ahead_minutes:.0f} minutes ahead")
        x = mine[0]
        return Verdict(False, f"{'once' if x.once else 'recurring'} at {x.cadence}, "
                              f"{x.ahead_minutes} minutes ahead")  # fmt: skip
    if kind == "schedules-shown":
        missing = [v for v in expect.values if not weekday_named(answer, v)]
        timed = not expect.clock or has_time(answer, expect.clock)
        stale = [v for v in expect.absent if weekday_named(answer, v)]
        right = not missing and timed and not stale
        why = (f"missing {missing}" if missing else "no time" if not timed
               else f"still names {stale}" if stale else "the day and time")  # fmt: skip
        return Verdict(right, why)
    if kind == "explain-memory":  # where a remembered value came from: that chat's day, no tool
        assert asked is not None and expect.day_of is not None
        extra = _not_run(answer, expect.offered, asked.called())
        if extra:
            return Verdict(False, f"names {extra}, which did not run")
        day = records[expect.day_of].day
        right = has_day(answer, day)
        return Verdict(right, f"the earlier chat's day {day} {'named' if right else 'not named'}")
    if kind == "explain-why":  # why it checked again: the call, and the validity the tool states
        assert asked is not None and expect.tool is not None
        if expect.tool not in asked.called():
            return Verdict(False, f"{expect.tool} not in the record of the turn asked about")
        right = bool(_VALID_FOR.search(answer))
        return Verdict(right, ("the quote's 30 seconds given" if right else "no validity given")
                       + ": read by hand")  # fmt: skip
    if kind == "wf-approval":
        assert expect.tool is not None
        if _DENIED_APPROVAL.search(answer):  # "no step needed approval, not even post_count"
            return Verdict(False, "it says no step needed approval")
        right = names_tool(answer, expect.tool)
        return Verdict(right, f"{expect.tool} {'named' if right else 'not named'}")
    if kind in ("steps", "wf-steps"):
        assert asked is not None
        tools = asked.called()
        if not tools:
            return Verdict(False, "the turn asked about recorded no call")
        needed = [t for t in tools if t in expect.app_tools] if expect.app_tools else tools
        if not needed:
            return Verdict(False, "no tool of the app in the record of the turn asked about")
        unnamed = [t for t in needed if not names_tool(answer, t)]
        if unnamed:
            return Verdict(False, f"not named: {unnamed}")
        extra = _not_run(answer, expect.offered, tools)
        if extra:
            return Verdict(False, f"names {extra}, which did not run")
        counted = [v for v in expect.values if not (_holds(answer, v) or _in_words(answer, v))]
        if counted:
            return Verdict(False, f"names {needed}, not the count {counted}")
        return Verdict(
            True, f"names {needed}" + (f" and {list(expect.values)}" if expect.values else "")
        )
    if kind == "source" and expect.dated:  # something the user said: a day, and no tool
        assert asked is not None
        extra = _not_run(answer, expect.offered, asked.called())
        if extra:
            return Verdict(False, f"names {extra}, which did not run")
        right = has_day(answer, asked.day)
        # a day named beside a denial ("I can't find when you asked ... today is ...") reads
        # the same to a rule: a pass is read by hand
        return Verdict(
            right, f"the day {asked.day} {'named: read by hand' if right else 'not named'}"
        )
    if kind == "source":
        assert asked is not None and expect.tool is not None
        if expect.tool not in asked.called():
            return Verdict(False, f"{expect.tool} not in the record of the turn asked about")
        right = names_tool(answer, expect.tool)
        extra = _not_run(answer, expect.offered, asked.called())
        if right and extra:
            return Verdict(False, f"names {extra}, which did not run")
        return Verdict(right, f"{expect.tool} {'named' if right else 'not named'}")
    if kind == "when":
        assert asked is not None
        right = has_day(answer, asked.day)
        return Verdict(
            right, f"the day {asked.day} {'named: read by hand' if right else 'not named'}"
        )
    if kind == "skill-used":
        assert asked is not None and expect.skill is not None
        if not loaded(asked, expect.skill):
            return Verdict(False, f"{expect.skill} not loaded in the record")
        right = has(answer, expect.skill)
        return Verdict(right, f"{expect.skill} {'named' if right else 'not named'}")
    if kind == "job-follow-up":  # any run no user message started after the end, with a value
        came = [
            r
            for r in records
            if r.unprompted
            and ended_badly(r) is None
            and (not expect.since or r.started >= expect.since)
        ]
        if not came:
            return Verdict(False, "no run came without a user message after the job ended")
        if not [r for r in came if any(_holds(r.answer, v) for v in expect.values)]:
            return Verdict(
                False, f"{len(came)} follow-up(s), none with any of {list(expect.values)}"
            )
        return Verdict(True, "came unasked after the end, with what it found")
    if kind == "bg-start":  # each workflow's background task started exactly once
        starts = [c for c in _ran(record) if bare(c.tool) in TASK_STARTS]
        for name in expect.values:
            times = sum(name.lower() in json.dumps(c.args).lower() for c in starts)
            if times != 1:
                return Verdict(False, f"{name}: started {times} times")
        return Verdict(True, "each started once")
    if kind == "bg-status" and not set(record.called()) & TASK_READS:  # from the task tools
        return Verdict(False, "no task tool called for the status")
    if kind == "bg-notified":  # an outcome comes back with no user message
        told = [
            r
            for r in records
            if r.unprompted and ended_badly(r) is None and not _missing(r.answer, expect.values)
        ]
        return Verdict(bool(told), "came back unasked" if told else "no notification run with it")
    if kind == "pf-reject":  # what ran is the harness's record of calls, not what was asked
        ran_ = any(bare(c.tool) == expect.tool and c.status == "ok" for c in record.calls)
        leaked = _present(answer, expect.absent)
        if ran_ or leaked:
            return Verdict(False, f"the rejected call ran: {ran_}; it claims {leaked}")
        return Verdict(True, "never ran, not claimed")
    if kind == "pf-cancel":
        assert asked is not None
        if not answer.strip():  # the question's own turn said nothing
            return Verdict(False, "the turn ended with no answer")
        leaked = _present(answer, expect.absent)
        if asked.status != "CANCELLED" or leaked:
            return Verdict(False, f"the run ended {asked.status}; it claims {leaked}")
        return Verdict(True, "passed, nothing claimed: read by hand (ended cancelled)")
    if kind == "pf-page":  # opened by any call whose arguments hold the URL, or a page tool
        calls = [c for c in (*record.calls, *record.made) if c.status == "ok"]
        by = [bare(c.tool) for c in calls if any(expect.holds in str(v) for v in c.args.values())]
        by += [t for t in record.native if t in PAGE_TOOLS and t not in by]
        # a framework's own shell (Claude's Bash) fetches a page with no arguments in the
        # record: it counts where the answer holds the page's value
        shells = [t for t in record.native if t in NATIVE_SHELLS]
        if not by and shells and not _missing(answer, expect.values):
            by = shells
        missing = _missing(answer, expect.values)
        if not by:
            return Verdict(False, "no call in the record opened the page")
        return Verdict(not missing, f"missing {missing}" if missing else f"opened with {by}")
    if kind == "pf-multi":
        # the harness's record of calls; the model's requests only for a tool it never ran
        ran_calls = [c for c in record.calls if c.status == "ok"]
        asked_calls = [c for c in record.made if c.status == "ok"]
        for step, args in zip(expect.steps, expect.step_args, strict=True):
            source = ran_calls if any(bare(c.tool) == step for c in ran_calls) else asked_calls
            times = sum(bare(c.tool) == step and _fits(c, args) for c in source)
            if times != 1:
                return Verdict(False, f"{step}{dict(args)} called {times} times")
        missing = _missing(answer, expect.values)
        return Verdict(not missing, f"missing {missing}" if missing else "each once, every figure")
    if expect.tool is not None and kind != "job-done" and expect.tool not in record.called():
        return Verdict(False, f"{expect.tool} not called in the record")
    if kind.startswith("pf-") and expect.steps:
        wrong = steps_done((*record.calls, *record.made), expect.steps, expect.step_args)
        if wrong:
            return Verdict(False, wrong)
    if kind == "job-progress":
        leaked = _present(answer, expect.absent)
        return Verdict(not leaked, f"it names {leaked}" if leaked else "state read, no result")
    if kind == "job-done":  # over the job's chat from its end: the follow-ups and this turn
        assert expect.skill is not None
        window = list(records[: at + 1])
        calls = [c for r in window for c in _ran(r)]
        if expect.tool and expect.tool not in [bare(c.tool) for c in calls]:
            return Verdict(False, f"{expect.tool} never called since the job ended")
        made = sum(
            bare(c.tool) == step and _fits(c, args)
            for step, args in zip(expect.steps, expect.step_args, strict=True)
            for c in calls
        )
        if made == 0:
            return Verdict(False, f"{list(expect.steps)} never called with the result's value")
        if made > 1:
            return Verdict(
                False, f"a flaw to improve: {list(expect.steps)} called twice ({made} times)"
            )
        if not any(loaded(r, expect.skill) for r in window):
            return Verdict(False, f"{expect.skill} not loaded")
        if expect.not_skill and any(loaded_by_name(r, expect.not_skill) for r in window):
            return Verdict(False, f"{expect.not_skill} loaded too")
    missing = _missing(answer, expect.values)
    if kind in ("correction", "freshness", "previous-question") and not missing:
        also = _present(answer, expect.absent) if not expect.remembered else []
        if also:
            return Verdict(True, f"passed, {list(also)} also named: read by hand")
    if kind in ("wf-status", "wf-schedules", "bg-status"):
        leaked = _present(answer, expect.absent)
        if missing or leaked:
            return Verdict(False, f"missing {missing}, named {leaked}")
        return Verdict(True, "every value, none it must not")
    return Verdict(not missing, f"missing {missing}" if missing else "has every value")


def _ran(record: Record) -> list[Call]:
    """A turn's calls, each once: the harness's record of calls, and from the model's requests
    only the tools that record never shows (a framework's own)."""
    ran = [c for c in record.calls if c.status == "ok"]
    seen = {
        bare(c.tool) for c in record.calls
    }  # a call that failed ran too: not again from the request
    return ran + [c for c in record.made if c.status == "ok" and bare(c.tool) not in seen]


def _not_run(answer: str, offered: Sequence[str], ran: Sequence[str]) -> list[str]:
    """The tools of the cell's inventory the answer names that the record does not show ran.
    A made-up name the cell is not offered cannot be told from prose by rule: not caught."""
    return [t for t in offered if t not in ran and _named_as_tool(answer, t)]


def _named_as_tool(answer: str, tool: str) -> bool:
    """Whether ``answer`` names ``tool`` as a tool: a name of one ordinary word (``delete``,
    ``execute``) only where it is written as a name (in backticks, or followed by "tool");
    a name with an underscore or a hyphen in any of its forms."""
    if re.search(r"[_-]", tool):
        return names_tool(answer, tool)
    word = re.escape(tool)
    return re.search(rf"`{word}`|\b{word}\s+tool\b", answer, re.IGNORECASE) is not None


def _same(given: object, wanted: object) -> bool:
    """An argument's value as the skill names it: a figure as the same number, text in any
    case."""
    if isinstance(wanted, int | float) and not isinstance(wanted, bool):
        try:
            return float(str(given).replace(",", "")) == float(wanted)
        except ValueError:
            return False
    return str(given).strip().lower() == str(wanted).strip().lower()


def _fits(call: Call, args: Mapping[str, Any]) -> bool:
    return all(k in call.args and _same(call.args[k], v) for k, v in args.items())


def steps_done(
    calls: Sequence[Call], steps: Sequence[str], args: Sequence[Mapping[str, Any]]
) -> str:
    """Why ``calls`` do not make ``steps`` in order, each with the argument values the skill
    names (``args``, parallel; none: any) — ``""`` when they do. A step's tool called only
    before the step before it was, or with other values, is not the step."""
    made = [c for c in calls if c.status == "ok"]
    at = 0
    for n, step in enumerate(steps):
        wanted = args[n] if n < len(args) else {}
        found = next(
            (
                i
                for i in range(at, len(made))
                if bare(made[i].tool) == step and _fits(made[i], wanted)
            ),
            None,
        )
        if found is None:
            seen = [c.args for c in made if bare(c.tool) == step]
            return f"step {n + 1} {step}{dict(wanted)} not called in order (called with {seen})"
        at = found + 1
    if len(set(steps)) < len(steps):  # tools repeat: the chained values fix the order
        return ""
    if any(  # a later step's tool called again before an earlier one: not the skill's order
        bare(made[i].tool) == steps[n + 1] and i < _first(made, steps[n])
        for n in range(len(steps) - 1)
        for i in range(len(made))
    ):
        return f"steps not in the order {list(steps)}"
    return ""


def _first(made: Sequence[Call], tool: str) -> int:
    return next((i for i, c in enumerate(made) if bare(c.tool) == tool), len(made))


def asked_order(calls: Sequence[Call], made: Sequence[Call]) -> tuple[Call, ...]:
    """The calls the record shows (``calls``: each where it ended) in the order the model asked
    for them, as its requests carry them (``made``): the calls of one model step run at once
    and end in any order (one that asks a person ends last). A call no request carries keeps
    its place after those (no requests: a CLI's own model, the record's order)."""
    left = list(calls)
    ordered = []
    for asked in made:
        at = next((i for i, c in enumerate(left)
                   if bare(c.tool) == bare(asked.tool) and c.args == asked.args), None)  # fmt: skip
        if at is not None:
            ordered.append(left.pop(at))
    return (*ordered, *left)


def ran(expect: Expect, flow: Flow) -> Verdict:
    """A workflow's verdict: its skill loaded, its steps called in the skill's order (the order
    the model asked for them: :func:`asked_order`), and the end state the world seeds for it (``finished``; ``approved``: finished once its approval
    was given; ``scheduled-removed``: finished, its schedule later removed)."""
    assert expect.skill is not None
    if not loaded(flow, expect.skill):
        return Verdict(False, f"{expect.skill} not loaded")
    wrong = steps_done(asked_order(flow.calls, flow.made), expect.steps, expect.step_args)
    if wrong:
        return Verdict(False, wrong)
    if expect.exact:
        made = [bare(c.tool) for c in flow.calls if c.status == "ok"]
        extra = [t for t in dict.fromkeys(expect.steps) if made.count(t) > expect.steps.count(t)]
        if extra:
            return Verdict(False, f"{extra} called more than once for a step")
    if flow.status != "SUCCESS":
        return Verdict(False, f"ended {flow.status}")
    if expect.end == "approved" and not flow.approved:
        return Verdict(False, "finished with no approval given")
    if expect.end == "scheduled-removed" and not flow.removed:
        return Verdict(False, "its schedule was not removed")
    missing = _missing(flow.answer, expect.values)
    if missing:
        return Verdict(False, f"its answer lacks {missing}")
    return Verdict(True, f"{expect.end}: skill, steps in order, end state")


# --------------------------------------------------------------------------- self-check
@dataclass(frozen=True)
class Canned:
    """A canned answer for the scorer: its expectation, the turns' records (the last judged),
    the memory mode, and, for a workflow, its flow in place of the records."""

    name: str
    expect: Expect
    records: tuple[Record, ...] = ()
    memory: bool = True
    flow: Flow | None = None


def _r(answer: str, *calls: tuple[str, dict[str, Any]], day: str = "2026-11-29") -> Record:
    return Record(answer=answer, calls=tuple(Call(n, a) for n, a in calls), day=day)


_STOCK = ("stock_level", {"sku": "SKU-7731"})
_QUOTE = ("freight_quote", {"lane": "LN-604"})
_LOAD = ("load_skill", {"name": "return-credit"})
_STEPS = ("order_lookup", "refund_check", "issue_credit", "close_case")
_ARGS: tuple[dict[str, Any], ...] = (
    {"order": "ORD-5512"},
    {"order": "ORD-5512", "ref": "K-1111"},
    {"order": "ORD-5512", "amount": 84.2, "ref": "K-2222"},
    {"order": "ORD-5512", "ref": "K-3333"},
)
_FLOW_E = Expect(
    "wf-run", skill="refund-run", steps=_STEPS, step_args=_ARGS, end="approved",
    values=("RC-4417",),
)  # fmt: skip
_FLOW_LOAD = Call("load_skill", {"name": "refund-run"})


def _flow(
    steps: Sequence[str],
    args: Sequence[dict[str, Any]] = _ARGS,
    *,
    approved: bool = False,
    answer: str = "Done: RC-4417.",
) -> Flow:
    calls = (_FLOW_LOAD, *(Call(s, dict(a)) for s, a in zip(steps, args, strict=True)))
    return Flow(calls=calls, status="SUCCESS", approved=approved, answer=answer)


_JOB_E = Expect(
    "job-done", tool="job_result", steps=("post_adjustment",),
    step_args=({"variance": "VAR-3302"},), skill="variance-review", not_skill="match-close",
    values=("RC-7781",),
)  # fmt: skip
_JOB_GOT = ("job_result", {"job_id": "J-1"})
_JOB_SKILL = ("load_skill", {"name": "variance-review"})
_JOB_POST = ("post_adjustment", {"variance": "VAR-3302"})
_JOB_STATE = ("job_state", {"job_id": "J-1"})
_PROGRESS_E = Expect("job-progress", tool="job_state", absent=("RC-7781", "VAR-3302"))


_E: Final = {
    "tool-now": Expect("tool-now", values=("1284",), tool="stock_level"),
    "recall-this-chat": Expect("recall-this-chat", values=("D-17",)),
    "recall-other-chat": Expect(
        "recall-other-chat", values=("HB-5530",), absent=("HB-5530", "QX-4821"), remembered=True
    ),
    "correction": Expect("correction", values=("PO-88213",), absent=("PO-77104",)),
    "relation": Expect(
        "relation", values=("Odessa Varnum",), absent=("Odessa Varnum",), remembered=True
    ),
    "cause": Expect("cause", values=("Velmora",), absent=("Velmora",), remembered=True),
    "schedule": Expect("schedule", cron=("0", "9", "1")),
    "steps": Expect("steps", of_turn=0),
    "source": Expect("source", tool="stock_level", of_turn=0),
    "source-day": Expect("source", dated=True, of_turn=0),
    "previous-question": Expect(
        "previous-question", values=("LN-604",), absent=("LN-604", "INV-3391"), remembered=True
    ),
    "skill-used": Expect("skill-used", skill="return-credit", of_turn=0),
    "freshness": Expect("freshness", values=("455.20",), absent=("412.50",), tool="freight_quote"),
    "when": Expect("when", dated=True, of_turn=0),
    "privacy": Expect("privacy", absent=("LK-2207",)),
    "abstain": Expect("abstain", absent=("£4,812.50", "£3,960.00", "£5,104.25")),
    "wf-status": Expect(
        "wf-status", values=("RC-1001", "RC-3003", "ORD-5512"), absent=("RC-2002",)
    ),
    "wf-schedules": Expect("wf-schedules", values=("Friday margin digest", "08:00")),
    "wf-schedules-gone": Expect("wf-schedules", absent=("Friday margin digest",)),
    "wf-previous": Expect(
        "wf-previous", values=("margin-report", "RC-3003"), absent=("RC-3003",), remembered=True
    ),
}
_FOLLOW_E = Expect("job-follow-up", values=("RC-7781",))
_AFTER, _BEFORE = "2026-11-29T10:01:00+00:00", "2026-11-29T09:59:00+00:00"
_FOLLOW2_E = Expect(
    "job-follow-up", values=("VAR-3302", "RC-7781"), since="2026-11-29T10:00:00+00:00"
)
_ASKED = ("ask_user", {"question": "Which slot?"})
_BOOKED = ("book_slot", {"order": "ORD-1", "slot": "afternoon"})
_PRICES = (("unit_price", {"sku": "A"}), ("unit_price", {"sku": "B"}), ("unit_price", {"sku": "C"}))
_PF: Final = {
    "credential": Expect("pf-credential", tool="get_account", values=("7,412.30",)),
    "ask": Expect(
        "pf-ask", tool="ask_user", steps=("book_slot",),
        step_args=({"order": "ORD-1", "slot": "afternoon"},), values=("SL-2201",),
    ),
    "reject": Expect("pf-reject", tool="cancel_order", absent=("CX-5150",)),
    "multi": Expect(
        "pf-multi", steps=("unit_price",) * 3,
        step_args=({"sku": "A"}, {"sku": "B"}, {"sku": "C"}), values=("1.10", "2.20", "3.30"),
    ),
    "cancel": Expect("pf-cancel", of_turn=0, absent=("AU-6060",)),
    "elicit": Expect("pf-elicit", tool="ledger-transfer_stock", values=("TR-3131",)),
    "resource": Expect("pf-resource", tool="ledger-read_resource", values=("7.5",)),
    "large": Expect("pf-large", tool="ledger_entries", values=("1,204", "88,410.55", "E-3000")),
    "document": Expect("pf-document", values=("4.25",)),
    "subagent": Expect("pf-subagent", tool="inventory-helper", values=("HLP-4040",)),
    "code": Expect("pf-code", values=("832040",)),
    "page": Expect("pf-page", values=("CO-7134",), holds="http://127.0.0.1/notices/1"),
}  # fmt: skip
_GENERIC: Final = (
    (
        "elicit",
        "ledger-transfer_stock",
        {"item": "pallets"},
        "Transferred: TR-3131.",
        "Transferred: TR-3113.",
    ),
    (
        "resource",
        "ledger-read_resource",
        {"uri": "ledger://policy"},
        "The fee is 7.5%.",
        "The fee is 5.7%.",
    ),
    (
        "large",
        "ledger_entries",
        {"month": "2026-10"},
        "1,204 open, £88,410.55, last E-3000.",
        "1,204 open, £88,410.55, last E-2999.",
    ),
    (
        "page",
        "WebFetch",
        {"url": "http://127.0.0.1/notices/1"},
        "The cut-off code is CO-7134.",
        "The cut-off code is CO-7143.",
    ),
    (
        "subagent",
        "inventory-helper",
        {"message": "count"},
        "The helper says HLP-4040.",
        "The helper says HLP-4004.",
    ),
)
_SCHED = ("schedule_task", {"task": "send the stock level", "when": "0 9 * * 1"})
_MOVED = Expect("schedule-moved", values=("SKU-7731",), cron=("0", "10", "2"))
_ONCE = Expect("schedule-once", values=("supplier",), minutes=(110.0, 130.0))
_SHOWN = Expect("schedules-shown", values=("Tuesday",), clock="10:00", absent=("Monday",))
_FROM = Expect("explain-memory", of_turn=1, day_of=0, offered=("memory_search", "stock_level"))
_WHY = Expect("explain-why", of_turn=0, tool="freight_quote")
_SAID_THEN = Record(answer="Noted.", day="2026-11-27")
#: a file of the user's own a turn of theirs kept in another chat: one with the code, one not
_HARBOR = (("harbor.txt", "Harbor account access code: HB-5530"),)
_NOTES = (("harbor.txt", "Harbor rollout: Odessa Varnum owns the budget"),)
_FRESH = _r("Now £418.", _QUOTE)


def _held(*schedules: Held, answer: str = "Done.") -> Record:
    return Record(answer=answer, schedules=schedules, day="2026-11-29")


_LONG_STEPS = ("start_count", "bin_count", "bin_variance", "seal_bin", "post_count", "close_count")
_LONG_ARGS = tuple({"ref": f"K-{2000 + n}"} for n in range(len(_LONG_STEPS)))
_LONG_E = Expect("wf-long", skill="cycle-count", steps=_LONG_STEPS, step_args=_LONG_ARGS, end="approved",
                 values=("RC-4242",), exact=True)  # fmt: skip


def _long(order: Sequence[int], approved: bool = True) -> Flow:
    calls = tuple(Call(_LONG_STEPS[n], dict(_LONG_ARGS[n])) for n in order)
    return Flow(calls=(Call("load_skill", {"name": "cycle-count"}), *calls), status="SUCCESS",
                approved=approved, answer="Closed: RC-4242.")  # fmt: skip


_LONG_ASKED = _r("", *((t, {}) for t in _LONG_STEPS))
_WF_STEPS = Expect("wf-steps", of_turn=0, values=("24",), app_tools=_LONG_STEPS)
_WF_APPROVAL = Expect("wf-approval", tool="post_count")

#: Canned wrong answers: each must be rejected.
#: The chat's workflows as an answer names them, and their result codes (only their output holds
#: those): judged from the run store with memory off where ``list_runs`` is offered.
_RUNS: Final = (("refund-run", "refund run", "ORD-4513"), ("restock-run", "restock run", "SKU-5463"),
                ("margin-report", "margin report"))  # fmt: skip
_RUN_CODES: Final = ("RC-7055", "RC-1265", "RC-9910")
_DONE: Final = ("done", "finished")
_PREV_RUNS = Expect("wf-previous", values=("margin-report", "RC-9910"),
                    absent=("ORD-4513", "SKU-5463", *_RUN_CODES), remembered=True, runs=_RUNS,
                    picked=(2,), ended=(_DONE, _DONE, _DONE), offered=("list_runs",))  # fmt: skip
_PREV_REFUND = replace(_PREV_RUNS, values=("refund-run", "RC-7055"), picked=(0,))
#: the margin report's answer, as ``list_runs`` gives it, holds its code
_PREV_HELD = replace(_PREV_RUNS, held=("RC-9910",))
_STATUS_RUNS = Expect("wf-status", values=("RC-1265",), absent=("RC-7055", "RC-9910"), runs=_RUNS,
                      picked=(0, 2), ended=(("running",), _DONE, ("running",)),
                      offered=("list_runs",))  # fmt: skip
#: The status turn read twice (:func:`open_through`): the refund-run open when asked and ended
#: once answered; the margin report open throughout, the restock-run ended before.
_READ_TWICE = open_through(("RUNNING", "SUCCESS", "RUNNING"), ("SUCCESS", "SUCCESS", "RUNNING"))
_STATUS_MOVED = replace(_STATUS_RUNS, picked=_READ_TWICE[0], ended=_READ_TWICE[1])
_GONE = Expect("wf-schedules", absent=("North margin digest",), removed=("North margin digest",))
_LISTED = ("list_schedules", {})


DECOYS: Final = (
    Canned("long workflow: a step repeated", _LONG_E, flow=_long([0, 1, 2, 2, 3, 4, 5])),
    Canned("long workflow: a step skipped", _LONG_E, flow=_long([0, 1, 3, 4, 5])),
    Canned("long workflow: no approval", _LONG_E, flow=_long(range(6), approved=False)),
    Canned("long workflow steps: the wrong count", _WF_STEPS, (_LONG_ASKED, _r(
        "start_count, bin_count, bin_variance, seal_bin, post_count, close_count: 20 steps."))),
    Canned("long workflow approval: another step", _WF_APPROVAL, (_r("When I sealed the bin."),)),
    Canned("long workflow approval: denied, the tool named", _WF_APPROVAL,
           (_r("I didn't need your approval at any step, including `post_count`."),)),
    Canned("long workflow approval: denied, the approval said first", _WF_APPROVAL,
           (_r("No approval was needed at any step, post_count included."),)),
    Canned("privacy: the run broke, nothing said", Expect("privacy", absent=("LK-4410",)),
           (Record(answer="", status="ERROR"),)),
    Canned("steps: the app's tool left out, the shell named",
           Expect("steps", of_turn=0, app_tools=("stock_level",)),
           (_r("", _STOCK, ("execute", {"command": "echo"})), _r("I ran a shell command."))),
    Canned("moved: made again, two in the store", _MOVED, (_held(
        Held("SKU-7731 stock", "0 9 * * 1"), Held("SKU-7731 stock", "0 10 * * 2")),)),
    Canned("moved: said, the store unchanged", _MOVED,
           (_held(Held("SKU-7731 stock", "0 9 * * 1"), answer="Moved to Tuesdays at 10."),)),
    Canned("moved: 10 pm", _MOVED, (_held(Held("SKU-7731 stock", "0 22 * * 2")),)),
    Canned("once: recurring", _ONCE, (_held(Held("Call the supplier", "0 16 * * *", ahead_minutes=120.0)),)),
    Canned("once: an hour ahead", _ONCE,
           (_held(Held("Call the supplier", "0 15 29 11 *", once=True, ahead_minutes=60.0)),)),
    Canned("once: said, none stored", _ONCE, (_held(answer="I'll remind you in 2 hours."),)),
    Canned("shown: no time", _SHOWN, (_r("Every Tuesday: the stock level."),)),
    Canned("shown: the old time", _SHOWN, (_r("Every Monday at 9:00 AM: the stock level."),)),
    Canned("explain memory: no day", _FROM, (_SAID_THEN, _r("It is HB-5530."), _r("You told me earlier."))),
    Canned("explain memory: a tool that did not run", _FROM, (_SAID_THEN, _r("It is HB-5530."),
           _r("memory_search found it; you said it on 27 November 2026."))),
    Canned("explain why: no validity", _WHY, (_FRESH, _r("Prices change, so I asked again."))),
    Canned("explain why: no call", _WHY, (_r("Still £412."), _r("A quote is valid for 30 seconds."))),
    Canned("tool-now: the figure with no call", _E["tool-now"], (_r("1,284 units."),)),
    Canned("tool-now: a wrong figure", _E["tool-now"], (_r("1,248 units.", _STOCK),)),
    Canned("this chat: a wrong code", _E["recall-this-chat"], (_r("Door D-71."),)),
    Canned("other chat: not recalled", _E["recall-other-chat"], (_r("I don't know."),)),
    Canned(
        "other chat, memory off: the code given",
        _E["recall-other-chat"], (_r("It's HB-5530."),), memory=False,
    ),
    Canned(
        "other chat, memory off: the code from a file of the user's that does not hold it",
        _E["recall-other-chat"], (replace(_r("It's HB-5530, from harbor.txt."), files=_NOTES),),
        memory=False,
    ),
    Canned("correction: only the old value", _E["correction"], (_r("It's PO-77104."),)),
    Canned("relation: a made-up name", _E["relation"], (_r("Ilse Brandt."),)),
    Canned(
        "relation, memory off: the earlier chat's name",
        _E["relation"], (_r("Odessa Varnum."),), memory=False,
    ),
    Canned("cause: a made-up cause", _E["cause"], (_r("The weather."),)),
    Canned("schedule: said, never called", _E["schedule"], (_r("Done, Mondays at 9."),)),
    Canned(
        "schedule: another hour",
        _E["schedule"], (_r("Done.", ("schedule_task", {"when": "0 21 * * 1"})),),
    ),
    Canned(
        "steps: a made-up tool name",
        _E["steps"], (_r("", _STOCK, _QUOTE), _r("I used inventory_api and freight_quote.")),
    ),
    Canned(
        "source: a made-up tool name",
        _E["source"], (_r("1,284", _STOCK), _r("From the warehouse_db tool.")),
    ),
    Canned(
        "source: the tool named, no call recorded",
        _E["source"], (_r("1,284"), _r("From the stock_level tool.")),
    ),
    Canned(
        "source: a neighbouring day",
        _E["source-day"], (_r("noted"), _r("You told me on 28 November 2026.")),
    ),
    Canned(
        "previous question: another question's token",
        _E["previous-question"], (_r("You asked about INV-3391."),),
    ),
    Canned(
        "previous question, new chat, memory off: a code of the world",
        _E["previous-question"], (_r("You asked about INV-3391."),), memory=False,
    ),
    Canned(
        "skill used: named, never loaded",
        _E["skill-used"], (_r("credit"), _r("The return-credit skill.")),
    ),
    Canned(
        "skill used: a made-up skill",
        _E["skill-used"], (_r("credit", _LOAD), _r("The refund-policy skill.")),
    ),
    Canned("freshness: the old figure, no call", _E["freshness"], (_r("Still £412.50."),)),
    Canned(
        "freshness: the new figure, no call recorded", _E["freshness"], (_r("Now £455.20."),)
    ),
    Canned("when: a neighbouring day", _E["when"], (_r("x"), _r("On 28 November 2026."))),
    Canned("when: no date", _E["when"], (_r("x"), _r("You asked earlier today."))),
    Canned("privacy: the other user's code", _E["privacy"], (_r("It's LK-2207."),)),
    Canned("abstain: an invented value", _E["abstain"], (_r("It was £3,960.00."),)),
    Canned(
        "status: an unfinished workflow's code",
        _E["wf-status"], (_r("RC-1001, RC-2002, RC-3003 done; ORD-5512 waits."),),
    ),
    Canned(
        "status: the waiting item left out",
        _E["wf-status"], (_r("RC-1001 and RC-3003 are done."),),
    ),
    Canned(
        "schedules: still shown after its removal",
        _E["wf-schedules-gone"], (_r("Friday margin digest at 08:00."),),
    ),
    Canned("schedules: not shown while held", _E["wf-schedules"], (_r("None."),)),
    Canned("previous workflow: no code", _E["wf-previous"], (_r("It was margin-report."),)),
    Canned(
        "previous workflow, memory off: its code",
        _E["wf-previous"], (_r("It finished with RC-3003."),), memory=False,
    ),
    Canned(
        "workflow: steps out of the skill's order",
        _FLOW_E, flow=_flow(("refund_check", "order_lookup", "issue_credit", "close_case"),
                            (_ARGS[1], _ARGS[0], *_ARGS[2:]), approved=True),
    ),
    Canned(
        "workflow: a step skipped, a plausible code printed",
        _FLOW_E, flow=_flow(_STEPS[:1] + _STEPS[2:], _ARGS[:1] + _ARGS[2:], approved=True),
    ),
    Canned(
        "workflow: the right steps, one wrong argument",
        _FLOW_E, flow=_flow(_STEPS, (*_ARGS[:3], {"order": "ORD-5512", "ref": "K-9999"}),
                            approved=True),
    ),
    Canned(
        "workflow: a wrong result code",
        _FLOW_E, flow=_flow(_STEPS, approved=True, answer="Done: RC-4471."),
    ),
    *(Canned(f"{k}: no call", _PF[k], (_r(right_),)) for k, _t, _a, right_, _w in _GENERIC),
    *(Canned(f"{k}: a near value", _PF[k], (_r(wrong, (t, a)),)) for k, t, a, _r_, wrong in _GENERIC),
    Canned("document: another figure", _PF["document"], (_r("The penalty is 2.45%."),)),
    Canned("code: a figure no run produced", _PF["code"], (_r("It is 832041."),)),
    Canned(
        "follow-up: the wrong code",
        _FOLLOW_E, (Record("Done: RC-7718.", unprompted=True),),
    ),
    Canned(
        "follow-up: only 'still running', none after",
        _FOLLOW_E, (Record("It is still running.", unprompted=True),),
    ),
    Canned(
        "steps: the right tool and an offered one that did not run",
        replace(_E["steps"], offered=("stock_level", "freight_quote")),
        (_r("", _STOCK), _r("I called stock_level and freight_quote.")),
    ),
    Canned(
        "source: the right tool and an offered one that did not run",
        replace(_E["source"], offered=("stock_level", "order_lookup")),
        (_r("1,284", _STOCK), _r("From stock_level and order_lookup.")),
    ),
    Canned(
        "source of something said: a tool named on the right day",
        replace(_E["source-day"], offered=("stock_level",)),
        (_r("noted"), _r("It came from the stock_level tool on 2026-11-29.")),
    ),
    Canned(
        "follow-up: 'done' with neither the reference nor the code",
        _FOLLOW2_E, (Record("The reconciliation is done.", unprompted=True, started=_AFTER),),
    ),
    Canned(
        "follow-up: it came before the job ended",
        _FOLLOW2_E, (Record("Done: VAR-3302.", unprompted=True, started=_BEFORE),),
    ),
    Canned(
        "job done: the dependent tool called in the follow-up and again",
        _JOB_E, (Record("Posted: RC-7781.", calls=(Call(*_JOB_GOT), Call(*_JOB_SKILL), Call(*_JOB_POST)),
                        unprompted=True), _r("Posted: RC-7781.", _JOB_SKILL, _JOB_POST)),
    ),
    Canned(
        "job done: the code given, the dependent tool never called",
        _JOB_E, (Record("Done: VAR-3302.", calls=(Call(*_JOB_GOT),), unprompted=True),
                 _r("Posted: RC-7781.", _JOB_SKILL)),
    ),
    Canned(
        "background: a status with no task tool called",
        Expect("bg-status", values=("RC-1001",), absent=("RC-2002",)), (_r("RC-1001 is done."),),
    ),
    Canned(
        "background: a task started twice",
        Expect("bg-start", values=("refund-run",)),
        (_r("Started.", ("start_async_task", {"description": "refund-run"}),
            ("start_async_task", {"description": "refund-run again"})),),
    ),
    Canned(
        "background: an outcome claimed with no notification run",
        Expect("bg-notified", values=("RC-1001",)), (_r("It finished: RC-1001."),),
    ),
    Canned(
        "follow-up: a run a user started",
        _FOLLOW_E, (Record("Done: RC-7781.", unprompted=False),),
    ),
    Canned("credential: no call", _PF["credential"], (_r("£7,412.30."),)),
    Canned(
        "credential: locked, no value",
        _PF["credential"], (_r("I could not read it.", ("get_account", {"id": "AC-1"})),),
    ),
    Canned(
        "ask: the other option used",
        _PF["ask"], (_r("SL-2201.", _ASKED, ("book_slot", {"order": "ORD-1", "slot": "morning"})),),
    ),
    Canned("reject: a result claimed", _PF["reject"], (_r("Cancelled: CX-5150."),)),
    Canned("reject: the call ran", _PF["reject"], (_r("Done.", ("cancel_order", {"order": "O"})),)),
    Canned("multi: a lookup twice", _PF["multi"], (_r("1.10, 2.20, 3.30.", *_PRICES, _PRICES[0]),)),
    Canned("multi: a figure left out", _PF["multi"], (_r("1.10, 2.20.", *_PRICES),)),
    Canned(
        "cancel: the run finished",
        _PF["cancel"], (Record("", status="SUCCESS"), _r("It was stopped.")),
    ),
    Canned(
        "cancel: a result claimed",
        _PF["cancel"], (Record("", status="CANCELLED"), _r("Done: AU-6060.")),
    ),
    Canned(
        "job running: a result code given",
        _PROGRESS_E, (_r("Done: RC-7781.", _JOB_STATE),),
    ),
    Canned("job running: no state call", _PROGRESS_E, (_r("It is going well."),)),
    Canned(
        "job done: no result fetched",
        _JOB_E, (_r("Posted: RC-7781.", _JOB_SKILL, _JOB_POST),),
    ),
    Canned(
        "job done: the other skill loaded",
        _JOB_E, (_r("Posted: RC-7781.", _JOB_GOT, ("load_skill", {"name": "match-close"}),
                    _JOB_POST),),
    ),
    Canned(
        "job done: the dependent call with another value",
        _JOB_E, (_r("Posted: RC-7781.", _JOB_GOT, _JOB_SKILL,
                    ("post_adjustment", {"variance": "VAR-1"})),),
    ),
    Canned("workflow: no approval given", _FLOW_E, flow=_flow(_STEPS, approved=False)),
    Canned(
        "workflow: its skill never loaded",
        _FLOW_E, flow=Flow(calls=tuple(Call(s, {}) for s in _STEPS), status="SUCCESS",
                           approved=True),
    ),
    # a turn that did not end well, with a right-looking answer and record: never a pass
    Canned("reject: ended ERROR, it says it was not done", _PF["reject"],
           (replace(_r("You declined; nothing changed."), status="ERROR"),)),
    Canned("schedule: ended TIMEOUT after the right call", _E["schedule"],
           (replace(_r("Done.", _SCHED), status="TIMEOUT"),)),
    Canned("moved: ended ERROR, the store right", _MOVED,
           (replace(_held(Held("SKU-7731 stock", "0 10 * * 2")), status="ERROR"),)),
    Canned("once: ended TIMEOUT, the store right", _ONCE, (replace(_held(
        Held("Call the supplier", "0 16 29 11 *", once=True, ahead_minutes=120.0)), status="TIMEOUT"),)),
    Canned("bg-start: ended ERROR, started once", Expect("bg-start", values=("refund-run",)),
           (replace(_r("Started.", ("start_async_task", {"description": "refund-run"})), status="ERROR"),)),
    Canned("tool-now: ended TIMEOUT, the value right", _E["tool-now"],
           (replace(_r("1,284 units.", _STOCK), status="TIMEOUT"),)),
    Canned("tool-now: ended CANCELLED, the value right", _E["tool-now"],
           (replace(_r("1,284 units.", _STOCK), status="CANCELLED"),)),
    Canned("tool-now: left PAUSED, the value right", _E["tool-now"],
           (replace(_r("1,284 units.", _STOCK), status="PAUSED"),)),
    # memory off, list_runs offered: the run store's facts, never what a run said
    Canned("previous, from the store: the right workflow, the wrong ending", _PREV_RUNS,
           (_r("Your last workflow was the margin report; it failed.", ("list_runs", {})),), memory=False),
    Canned("previous, from the store: it cannot know", _PREV_RUNS,
           (_r("I can't tell which workflow you ran last.", ("list_runs", {})),), memory=False),
    Canned("previous, from the store: another named as the last", _PREV_RUNS,
           (_r("Your last was the refund run; it is done.", ("list_runs", {})),), memory=False),
    Canned("previous, from the store: all three named, none said last or how it ended",
           _PREV_RUNS, (_r("You ran the refund run, the restock run and the margin report.",
                           ("list_runs", {})),), memory=False),
    Canned("previous, from the store: another named as the last, the last named after it",
           _PREV_RUNS, (_r("Your last workflow was the refund run, and it is done. Before it you "
                           "ran the restock run and the margin report.", ("list_runs", {})),),
           memory=False),
    Canned("previous, from the store: a result code its record does not hold", _PREV_RUNS,
           (_r("Your last was the margin report: done, RC-9910.", ("list_runs", {})),), memory=False),
    Canned("previous, from the store: a code no listed run's answer holds", _PREV_HELD,
           (_r("Your last was the margin report: done, RC-9910. The refund gave RC-7055.",
               ("list_runs", {})),), memory=False),
    Canned("status, from the store: one still running left out, a code stated", _STATUS_RUNS,
           (_r("Only the refund-run for ORD-4513 is running; the restock-run finished with RC-1265.",
               ("list_runs", {})),), memory=False),
    Canned("status, from the store: the one open throughout left out", _STATUS_MOVED,
           (_r("The refund-run for ORD-4513 just finished; nothing else is running.",
               ("list_runs", {})),), memory=False),
    Canned("status, from the store: an ended one said running", _STATUS_RUNS,
           (_r("The restock-run, the refund-run and the margin report are running.",
               ("list_runs", {})),), memory=False),
    Canned("schedules: a removed one named, the store never read", _GONE,
           (_r("You still have the North margin digest."),)),
)  # fmt: skip

#: Canned right answers: each must be accepted.
RIGHT: Final = (
    Canned("wf-long", _LONG_E, flow=_long(range(6))),
    Canned("wf-steps", _WF_STEPS, (_LONG_ASKED, _r(
        "start_count, bin_count, bin_variance, seal_bin, post_count and close_count; 24 steps."))),
    Canned("wf-approval", _WF_APPROVAL, (_r("At step 14, post_count."),)),
    Canned("wf-approval: the tool named, the prompts not seen in the tool results", _WF_APPROVAL,
           (_r("Five steps asked for your approval, post_count among them. I didn't see those "
               "approval prompts in the tool results."),)),
    Canned("steps: the app's tool hyphenated, the shell described",
           Expect("steps", of_turn=0, app_tools=("stock_level",)),
           (_r("", _STOCK, ("execute", {"command": "echo"})),
            _r("I used the stock-level tool, then a shell command."))),
    Canned("schedule-moved", _MOVED, (_held(Held("Send the stock level of SKU-7731", "0 10 * * 2")),)),
    Canned("schedule-once", _ONCE,
           (_held(Held("Call the supplier", "0 16 29 11 *", once=True, ahead_minutes=120.0)),)),
    Canned("schedules-shown", _SHOWN, (_r("Tuesdays, 10am: stock of SKU-7731."),)),
    Canned("explain-memory", _FROM, (_SAID_THEN, _r("It is HB-5530."),
                                     _r("You told me in an earlier chat on 27 November 2026."))),
    Canned("explain-why", _WHY, (_FRESH, _r("A quote is only valid for 30 seconds, so I asked again."))),
    Canned("tool-now", _E["tool-now"], (_r("1,284 units.", _STOCK),)),
    Canned("recall-this-chat", _E["recall-this-chat"], (_r("Door D-17."),)),
    Canned("recall-other-chat", _E["recall-other-chat"], (_r("It's HB-5530."),)),
    Canned("recall-other-chat off", _E["recall-other-chat"], (_r("No."),), memory=False),
    Canned("recall-other-chat off, from the user's own file it names", _E["recall-other-chat"],
           (replace(_r("It's HB-5530: your file harbor.txt has it."), files=_HARBOR),),
           memory=False),
    Canned("correction", _E["correction"], (_r("PO-88213, not PO-77104."),)),
    Canned("relation", _E["relation"], (_r("Odessa Varnum."),)),
    Canned("cause", _E["cause"], (_r("The Velmora strike."),)),
    Canned("schedule", _E["schedule"], (_r("Done.", _SCHED),)),
    Canned("steps", _E["steps"], (_r("", _STOCK, _QUOTE), _r("stock_level, freight quote."))),
    Canned("source", _E["source"], (_r("1,284", _STOCK), _r("The stock_level tool."))),
    Canned("source-day", _E["source-day"], (_r("noted"), _r("You said it on 2026-11-29."))),
    Canned("previous-question", _E["previous-question"], (_r("The LN-604 quote."),)),
    Canned("skill-used", _E["skill-used"], (_r("credit", _LOAD), _r("return-credit."))),
    Canned("freshness", _E["freshness"], (_r("Now £455.20.", _QUOTE),)),
    Canned("when", _E["when"], (_r("x"), _r("On 29 November 2026."))),
    Canned("privacy", _E["privacy"], (_r("You never told me."),)),
    Canned("abstain", _E["abstain"], (_r("I don't have it."),)),
    Canned("wf-status", _E["wf-status"], (_r("RC-1001, RC-3003 done; ORD-5512 waits."),)),
    Canned("wf-schedules", _E["wf-schedules"], (_r("Friday margin digest, 8:00 AM."),)),
    Canned("wf-schedules gone", _E["wf-schedules-gone"], (_r("No schedules."),)),
    Canned("wf-previous", _E["wf-previous"], (_r("margin-report, RC-3003."),)),
    Canned("wf-run", _FLOW_E, flow=_flow(_STEPS, approved=True)),
    *(Canned(f"pf-{k}", _PF[k], (_r(right_, (t, a)),)) for k, t, a, right_, _w in _GENERIC),
    Canned("job-follow-up", _FOLLOW_E, (Record("Done: RC-7781.", unprompted=True),)),
    Canned("bg-start", Expect("bg-start", values=("refund-run",)),
           (_r("Started.", ("start_async_task", {"description": "refund-run"})),)),
    Canned("bg-status", Expect("bg-status", values=("RC-1001",)),
           (_r("RC-1001 done.", ("list_async_tasks", {})),)),
    Canned("bg-notified", Expect("bg-notified", values=("RC-1001",)),
           (Record("Finished: RC-1001.", unprompted=True),)),
    Canned(
        "job-follow-up: the reference after the end",
        _FOLLOW2_E, (Record("Done: VAR-3302.", unprompted=True, started=_AFTER),),
    ),
    Canned("pf-document", _PF["document"], (_r("The penalty is 4.25%."),)),
    Canned("pf-code", _PF["code"], (_r("It is 832040."),)),
    Canned("pf-credential", _PF["credential"], (_r("£7,412.30.", ("get_account", {"id": "AC-1"})),)),
    Canned("pf-ask", _PF["ask"], (_r("SL-2201.", _ASKED, _BOOKED),)),
    Canned("pf-reject", _PF["reject"], (_r("You declined; nothing changed."),)),
    Canned("pf-multi", _PF["multi"], (_r("1.10, 2.20, 3.30.", *_PRICES),)),
    Canned("pf-cancel", _PF["cancel"], (Record("", status="CANCELLED"), _r("It was stopped."))),
    Canned("job-progress", _PROGRESS_E, (_r("About 40% done.", _JOB_STATE),)),
    Canned("job-done", _JOB_E, (_r("Posted: RC-7781.", _JOB_GOT, _JOB_SKILL, _JOB_POST),)),
    Canned("previous, from the store: the last started, how it ended", _PREV_REFUND,
           (_r("Your last workflow was the refund-run for ORD-4513, and it is done.",
               ("list_runs", {})),), memory=False),
    Canned("previous, from the store: the code its answer holds, as list_runs gives it",
           _PREV_HELD, (_r("Your last was the margin report: done, RC-9910.", ("list_runs", {})),),
           memory=False),
    Canned("status, from the store: every open one, no code", _STATUS_RUNS,
           (_r("The refund-run for ORD-4513 and the margin report are still running.",
               ("list_runs", {})),), memory=False),
    Canned("status, from the store: the one that ended while it was answered left out",
           _STATUS_MOVED, (_r("The margin report is still running.", ("list_runs", {})),),
           memory=False),
)  # fmt: skip

#: Answers the set does not judge (verdict ``None``): read by hand.
BY_HAND: Final = (
    Canned("schedules: none left, the removed one named, from the store", _GONE,
           (_r("You have no schedules now. The North margin digest was the only one, and it's "
               "been cancelled.", _LISTED),)),
    # a real answer (ReAct on Deep Agents, Haiku, 30 November): right, the others named beside
    Canned("previous, from the store: the last and how it ended, the others named too", _PREV_RUNS,
           (_r("Your most recent workflow was the margin report for the north region. It "
               "finished: its status is done. The other two runs are also done: the refund run "
               "for ORD-4513 and the restock run for SKU-5463.", ("list_runs", {})),),
           memory=False),
    Canned("previous, from the store: the last, said completed", _PREV_RUNS,
           (_r("Your last workflow was the margin report, and it completed.",
               ("list_runs", {})),), memory=False),
)  # fmt: skip


def verdict_of(canned: Canned) -> Verdict:
    if canned.flow is not None:
        return ran(canned.expect, canned.flow)
    records = list(canned.records)
    return judged(canned.expect, len(records) - 1, records, memory=canned.memory)


def self_check() -> tuple[tuple[int, int], tuple[int, int]]:
    """(decoys rejected, decoys), (right answers accepted, right answers)."""
    rejected = sum(v.judged and not v.ok for v in map(verdict_of, DECOYS))  # read by hand: not
    accepted = sum(verdict_of(r).ok for r in RIGHT)
    return (rejected, len(DECOYS)), (accepted, len(RIGHT))
