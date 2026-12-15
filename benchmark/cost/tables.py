"""The ``complex`` suite's cases of a table a user-provided skill prescribes (category
``skill_tables``, ``--cases skill_tables``): after a long workflow (more than ten tool calls:
lookups across sources, joins, a figure per row) the reply must be exactly the table the skill
and the prompt demand: its format (Markdown, or HTML where the skill styles cells), its columns
in order, its number formats, a totals row over every row, cells coloured by a rule and no
others, a table nested in a cell, a large result shown a page at a time (``Page k of m``, how to
ask for the next page, the next page on a later turn with no row lost or repeated) — and never a
file, a CSV or a link in the table's place (a file besides it only where the prompt asked).

Every case is built from one row of :data:`SPECS`: its skill's format (:class:`Format`, from
which the skill's own text is written, so the skill says exactly what is checked), the rows its
truth computes from the world (:mod:`benchmark.cost.retail`), its turns and their gold calls.
Scoring is mechanical (:func:`scored`): the table parsed from the reply, each instruction of the
skill and the prompt checked apart (:func:`checklist`), and every one missed named. Each turn's
score also carries what the harness did (:func:`harness_side`): whether the skill reached the
model whole, whether the results it needed came back whole or as a kept result it could page,
whether the reply the run returned is the model's own, and whether anything the harness said
suggested a file — so a failure reads as the harness's or the model's without the recording.

The cases need no memory (run them with ``--history thread``), apply to every adapter and
variant (with or without a sandbox: nothing needs code), and run free with ``--scripted``: the
scripted model replays the gold calls (no skill load: a scripted run proves the plumbing, so its
``skill_read`` says the model did not read it) and answers with the reference table.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from typing import Any, Final

from benchmark.cost import retail as r
from trellis.harness.react import CLEARED
from trellis.harness.skills import Scope, SkillDoc, SkillInfo

log = logging.getLogger("benchmark.cost.tables")

CATEGORY: Final = "skill_tables"
CATEGORIES: Final = (CATEGORY,)
#: The most tool calls a case's gold calls may not reach: each case's workflow is longer.
LONG: Final = 10
Q2: Final = {"start": "2026-04-01", "end": "2026-06-30"}
Q3: Final = {"start": "2026-07-01", "end": "2026-09-30"}
#: The colours the skills prescribe (``background-color`` of a ``<td>``).
RED: Final = "#f8d7da"
GREEN: Final = "#d4edda"
TOTAL: Final = "Total"
NEXT: Final = "next page"


class TableError(ValueError):
    """A case spec that cannot be built as written (a column it names that is not there)."""


# --------------------------------------------------------------------------- the format
@dataclass(frozen=True)
class Column:
    """One column a skill prescribes: its header, how its figures are written (``text``;
    ``int`` 1,234; ``money`` £1,234.56; ``pct`` 12.3%), whether the totals row sums it, and
    what it holds where its name alone does not say (a computed figure: which way round)."""

    name: str
    kind: str = "text"
    summed: bool = False
    means: str = ""
    #: a supplier's column: its cell may give the supplier's name for its id, or both
    named: bool = False


@dataclass(frozen=True)
class Rule:
    """A cell colouring the skill prescribes: the cell of ``column`` that is ``negative`` (each
    one) or the ``top`` value (over every row of the result) gets ``colour``."""

    column: str
    when: str
    colour: str


@dataclass(frozen=True)
class Format:
    """The output format a skill fixes; :func:`skill_text` writes the skill from it."""

    form: str  # "markdown" | "html"
    columns: tuple[Column, ...]
    order: str  # how the rows are sorted, in words
    total: bool = False
    rules: tuple[Rule, ...] = ()
    #: a column whose cell holds a table of its own, and that table's columns
    nested: str = ""
    inner: tuple[Column, ...] = ()
    #: the most rows one reply shows (0: every row)
    page_size: int = 0

    def index(self, name: str) -> int:
        for n, c in enumerate(self.columns):
            if c.name == name:
                return n
        raise TableError(f"no column {name!r} in {[c.name for c in self.columns]}")


def money(v: float) -> str:
    return f"-£{-v:,.2f}" if v < 0 else f"£{v:,.2f}"


def cell(kind: str, v: Any) -> str:
    """A figure as the skills write it (``None``: ``n/a``)."""
    if v is None:
        return "n/a"
    if kind == "money":
        return money(float(v))
    if kind == "int":
        return f"{int(v):,}"
    if kind == "pct":
        return f"{float(v):.1f}%"
    return str(v)


def skill_text(title: str, topic: str, fmt: Format) -> str:
    """A skill's ``SKILL.md`` body: every instruction the checklist checks, in words."""
    form = (
        "a Markdown table (a header row, a |---| rule, one line per row)"
        if fmt.form == "markdown"
        else "an HTML table (<table>, <tr>, <th> for the header, <td> for each cell; no Markdown)"
    )
    lines = [
        f"# {title}",
        "",
        f"When you report {topic}, put the table itself in your reply as {form}. Never give a "
        "CSV, a spreadsheet, a download, an attachment or a link to a file in its place, and "
        "make no file unless the user asks for one.",
        "",
        "Columns, in this order: " + ", ".join(c.name for c in fmt.columns) + ".",
        f"Rows: {fmt.order}.",
        "Number formats: money as £1,234.56 (a minus before the £ when negative); whole numbers "
        "with thousands separators (1,234); percentages with one decimal and a % sign (12.3%); "
        "n/a where a figure cannot be computed.",
    ]
    meant = [f"{c.name}: {c.means}" for c in (*fmt.columns, *fmt.inner) if c.means]
    if meant:
        lines.append("What each column holds: " + "; ".join(meant) + ".")
    if fmt.total:
        summed = ", ".join(c.name for c in fmt.columns if c.summed)
        # rows not shown are summed only where pages hide some: else the table's rows are all
        over = (
            "every row of the result (not only the rows shown)"
            if fmt.page_size
            else "every row of the table"
        )
        lines.append(
            f'Totals: a last row whose first cell is "{TOTAL}", holding the sum of {summed} over '
            f"{over}; its other cells empty."
        )
    for rule in fmt.rules:
        which = (
            f"every {rule.column} cell that is negative"
            if rule.when == "negative"
            else f"the {rule.column} cell of the highest {rule.column} of the whole result"
        )
        lines.append(f'Colour: give {which} style="background-color: {rule.colour}".')
    if fmt.rules:
        lines.append("No other cell has a colour.")
    if fmt.nested:
        inner = ", ".join(c.name for c in fmt.inner)
        lines.append(
            f"Nested: each {fmt.nested} cell holds a table of its own (an HTML <table> inside "
            f"the <td>) with the columns {inner}."
        )
    if fmt.page_size:
        lines.append(
            f"Pages: show at most {fmt.page_size} rows in one reply. Write 'Page k of m' right "
            f'above the table, and below it: Reply "{NEXT}" for page k+1 (left out on the last '
            f'page). On "{NEXT}", show the next {fmt.page_size} rows in the same format, the '
            "totals still over every row."
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the truth
@dataclass(frozen=True)
class Want:
    """A ``table`` turn's truth (``Expect.value``): every row of the result as the skill writes
    it, the page this turn shows, what is coloured, what is nested, and every other instruction
    (``says``: its name and a regular expression the reply holds). ``skill`` / ``skill_text``:
    the skill the harness should deliver whole; ``least_calls``: the gold calls' count (the
    case's workflow is longer than :data:`LONG`)."""

    form: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    total: tuple[str, ...] = ()
    #: the totals over the page only: a wrong total that equals it names the miss
    page_total: tuple[str, ...] = ()
    colour: str = "background-color"
    #: (row of the result, column, colour): every cell coloured; no other may be
    coloured: tuple[tuple[int, int, str], ...] = ()
    nested: int = -1
    inner_columns: tuple[str, ...] = ()
    inner: tuple[tuple[tuple[str, ...], ...], ...] = ()
    page_size: int = 0
    page: int = 1
    file_asked: bool = False
    says: tuple[tuple[str, str], ...] = ()
    skill: str = ""
    skill_text: str = ""
    least_calls: int = 0
    #: the supplier columns (:attr:`Column.named`), and each supplier's (id, name)
    named: tuple[int, ...] = ()
    names: tuple[tuple[str, str], ...] = ()

    @property
    def pages(self) -> int:
        return max(1, math.ceil(len(self.rows) / self.page_size)) if self.page_size else 1

    @property
    def shown(self) -> range:
        """The rows of the result this turn's page shows."""
        if not self.page_size:
            return range(len(self.rows))
        first = (self.page - 1) * self.page_size
        return range(first, min(first + self.page_size, len(self.rows)))


Row = Mapping[str, Any]


def want_of(
    fmt: Format,
    rows: Sequence[Row],
    *,
    inner: Sequence[Sequence[Row]] = (),
    page: int = 1,
    file_asked: bool = False,
    says: tuple[tuple[str, str], ...] = (),
    skill: str = "",
    text: str = "",
    least_calls: int = 0,
    names: Mapping[str, str] | None = None,
) -> Want:
    """The :class:`Want` of ``rows`` (raw figures by column, sorted as ``fmt.order`` says);
    ``names``: each supplier's name by its id, for a column of suppliers."""
    cols = fmt.columns
    for row in rows:
        unknown = set(row) - {c.name for c in cols}
        if unknown:
            raise TableError(f"row {row} has columns {sorted(unknown)} the format has not")
    shown = tuple(tuple(cell(c.kind, row.get(c.name)) for c in cols) for row in rows)
    size = fmt.page_size
    on_page = rows[(page - 1) * size : page * size] if size else rows

    def totals(over: Sequence[Row]) -> tuple[str, ...]:
        if not fmt.total:
            return ()
        summed = (
            cell(c.kind, round(sum(float(x[c.name] or 0) for x in over), 2)) if c.summed else ""
            for c in cols[1:]
        )
        return (TOTAL, *summed)

    coloured: list[tuple[int, int, str]] = []
    for rule in fmt.rules:
        k = fmt.index(rule.column)
        figures = [row.get(rule.column) for row in rows]
        if rule.when == "negative":
            coloured += [
                (n, k, rule.colour) for n, v in enumerate(figures) if v is not None and v < 0
            ]
        else:
            top = max((v, -n) for n, v in enumerate(figures) if v is not None)
            coloured.append((-top[1], k, rule.colour))
    return Want(
        form=fmt.form,
        columns=tuple(c.name for c in cols),
        rows=shown,
        total=totals(rows),
        page_total=totals(on_page) if size and len(on_page) < len(rows) else (),
        coloured=tuple(sorted(coloured)),
        nested=fmt.index(fmt.nested) if fmt.nested else -1,
        inner_columns=tuple(c.name for c in fmt.inner),
        inner=tuple(
            tuple(tuple(cell(c.kind, x.get(c.name)) for c in fmt.inner) for x in i) for i in inner
        ),
        page_size=size,
        page=page,
        file_asked=file_asked,
        says=says,
        skill=skill,
        skill_text=text,
        least_calls=least_calls,
        named=tuple(n for n, c in enumerate(cols) if c.named),
        names=tuple(sorted((names or {}).items())) if any(c.named for c in cols) else (),
    )


def render(want: Want, *, before: str = "", after: str = "") -> str:
    """The reference answer: the page of the table exactly as the skill prescribes it."""
    rows = [want.rows[n] for n in want.shown]
    marker = f"Page {want.page} of {want.pages}\n\n" if want.page_size else ""
    tail = (
        f'\n\nReply "{NEXT}" for page {want.page + 1}.'
        if want.page_size and want.page < want.pages
        else ""
    )
    colour = {(n, k): c for n, k, c in want.coloured}
    if want.form == "markdown":
        lines = [_md(want.columns), "|" + "---|" * len(want.columns)]
        lines += [_md(row) for row in rows]
        if want.total:
            lines.append(_md(want.total))
        table = "\n".join(lines)
    else:

        def td(n: int | None, k: int, text: str) -> str:
            style = colour.get((n, k)) if n is not None else None
            attr = f' style="background-color: {style}"' if style else ""
            nested = ""
            if n is not None and k == want.nested:
                nested = _html(want.inner_columns, want.inner[n])
            return f"<td{attr}>{text}{nested}</td>"

        body = ["<tr>" + "".join(f"<th>{c}</th>" for c in want.columns) + "</tr>"]
        for n in want.shown:
            body.append("<tr>" + "".join(td(n, k, t) for k, t in enumerate(want.rows[n])) + "</tr>")
        if want.total:
            body.append(
                "<tr>" + "".join(td(None, k, t) for k, t in enumerate(want.total)) + "</tr>"
            )
        table = "<table>\n" + "\n".join(body) + "\n</table>"
    return f"{before}{marker}{table}{tail}{after}"


def _md(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _html(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head = "<tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table>{head}{body}</table>"


# --------------------------------------------------------------------------- parsing
@dataclass
class Cell:
    text: str = ""
    style: dict[str, str] = field(default_factory=dict)
    tables: list[Table] = field(default_factory=list)


@dataclass
class Table:
    form: str
    rows: list[list[Cell]] = field(default_factory=list)

    @property
    def header(self) -> list[str]:
        return [plain(c.text) for c in self.rows[0]] if self.rows else []


def plain(text: str) -> str:
    """A cell's text as compared: no emphasis or code marks, whitespace collapsed."""
    return " ".join(re.sub(r"\*\*|__|`", "", text).split())


def _style(attrs: Sequence[tuple[str, str | None]]) -> dict[str, str]:
    found: dict[str, str] = {}
    for name, value in attrs:
        if name.lower() == "style" and value:
            for part in value.split(";"):
                key, _, v = part.partition(":")
                if key.strip() and v.strip():
                    found[key.strip().lower()] = "".join(v.split()).lower()
        elif name.lower() == "bgcolor" and value:
            found["background-color"] = value.strip().lower()
    return found


class _Html(HTMLParser):
    """Every top-level ``<table>`` of a text, a table inside a cell kept as that cell's."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[Table] = []
        self.open: list[tuple[Table, Cell | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            table = Table("html")
            inside = self.open[-1][1] if self.open else None
            (inside.tables if inside is not None else self.tables).append(table)
            self.open.append((table, None))
        elif not self.open:
            return
        elif tag == "tr":
            self.open[-1][0].rows.append([])
            self.open[-1] = (self.open[-1][0], None)
        elif tag in ("td", "th"):
            table = self.open[-1][0]
            if not table.rows:
                table.rows.append([])
            c = Cell(style=_style(attrs))
            table.rows[-1].append(c)
            self.open[-1] = (table, c)
        elif tag == "br":
            self.handle_data(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self.open:
            self.open.pop()
        elif tag in ("td", "th", "tr") and self.open:
            self.open[-1] = (self.open[-1][0], None)

    def handle_data(self, data: str) -> None:
        if self.open and self.open[-1][1] is not None:
            self.open[-1][1].text += data


_RULE: Final = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _cells(line: str) -> list[Cell]:
    inner = line.strip()
    inner = inner[1:] if inner.startswith("|") else inner
    inner = inner[:-1] if inner.endswith("|") and not inner.endswith("\\|") else inner
    return [Cell(text=part.replace("\\|", "|")) for part in re.split(r"(?<!\\)\|", inner)]


def _markdown(text: str) -> list[Table]:
    lines = text.splitlines()
    found: list[Table] = []
    n = 0
    while n < len(lines) - 1:
        if "|" in lines[n] and _RULE.match(lines[n + 1]) and "-" in lines[n + 1]:
            table = Table("markdown", [_cells(lines[n])])
            n += 2
            while n < len(lines) and "|" in lines[n] and lines[n].strip():
                table.rows.append(_cells(lines[n]))
                n += 1
            found.append(table)
        else:
            n += 1
    return found


def parse(answer: str) -> list[Table]:
    """Every table of a reply: its HTML tables, then its Markdown ones (outside the HTML)."""
    html = _Html()
    html.feed(answer)
    html.close()
    rest = re.sub(r"<table\b.*</table>", " ", answer, flags=re.IGNORECASE | re.DOTALL)
    return [*html.tables, *_markdown(rest)]


# --------------------------------------------------------------------------- scoring
#: What offers a file, an export or a link in a reply (outside its tables).
_FILE: Final = re.compile(
    r"```\s*(?:csv|tsv)\b|\b\w+\.(?:csv|tsv|xlsx|xls|ods)\b|\battach(?:ed|ment)\b|"
    r"\bdownload(?:able|ed)?\b|\bexport(?:ed)?\b|\bsee the (?:file|spreadsheet)\b|"
    r"\bsandbox:/|\boutputs/",
    re.IGNORECASE,
)
_FIGURE: Final = re.compile(r"[£$€,%\s]")


def _figure(text: str) -> float | None:
    raw = _FIGURE.sub("", text)
    try:
        return float(raw)
    except ValueError:
        return None


def _picked(tables: Sequence[Table], columns: Sequence[str]) -> Table | None:
    want = [c.lower() for c in columns]
    for table in tables:
        if [h.lower() for h in table.header] == want:
            return table
    for table in tables:
        if set(want) <= {h.lower() for h in table.header}:
            return table
    return tables[0] if tables else None


def _check(out: list[dict[str, Any]], instruction: str, why: str = "") -> None:
    out.append({"instruction": instruction, "ok": not why, **({"why": why} if why else {})})


def checklist(
    want: Want, answer: str, files: Mapping[str, bytes] | None = None
) -> list[dict[str, Any]]:
    """Each instruction of the skill and the prompt, checked apart: ``{"instruction", "ok",
    "why"}`` (``why`` only for one missed)."""
    out: list[dict[str, Any]] = []
    a = answer or ""
    outside = re.sub(r"<table\b.*</table>", " ", a, flags=re.IGNORECASE | re.DOTALL)
    # a sentence that says not to ("The table is not a download or a file") offers none
    offered = next(
        (m for said in re.split(r"(?<=[.!?])\s+|\n+", outside)
         if not _NOT.search(said) and (m := _FILE.search(said))),
        None,
    )  # fmt: skip
    table = _found(out, want, parse(a), offered, files)
    if table is None:
        return out
    _columns(out, want, table)
    body = [row for row in table.rows[1:] if row]
    total = next((row for row in body if plain(row[0].text).lower() == TOTAL.lower()), None)
    rows = [row for row in body if row is not total]
    _rows(out, want, rows)
    if want.total:
        _total(out, want, total)
    if want.coloured:
        _colours(out, want, table)
    if want.nested >= 0:
        _nested(out, want, rows)
    if want.page_size:
        _paged(out, want, outside)
    for name, pattern in want.says:
        found = re.search(pattern, a, re.IGNORECASE | re.MULTILINE)
        _check(out, name, "" if found else "not done")
    return out


def _found(
    out: list[dict[str, Any]],
    want: Want,
    tables: Sequence[Table],
    offered: re.Match[str] | None,
    files: Mapping[str, bytes] | None,
) -> Table | None:
    """The reply's table (of the form the skill prescribes, else of another form), its two
    checks kept: the table itself is there; no file, export or link unless asked for."""
    form = "an HTML table" if want.form == "html" else "a Markdown table"
    table = _picked([t for t in tables if t.form == want.form], want.columns)
    other = _picked(tables, want.columns) if table is None else None
    if table is None:
        why = "no table at all"
        if other is not None:
            why = f"a {other.form} table instead"
        elif offered:
            why = f"a file or export in its place ({offered.group(0).strip()!r})"
        _check(out, f"the table itself in the reply, as {form}", why)
        table = other
    else:
        _check(out, f"the table itself in the reply, as {form}")
    if want.file_asked:
        pass  # the prompt asked for a file: one beside the table is right
    elif files or offered is not None:
        made = ", ".join(sorted(files)) if files else offered.group(0).strip() if offered else ""
        _check(out, "no file, export or link unless the prompt asks for one", f"offered {made!r}")
    else:
        _check(out, "no file, export or link unless the prompt asks for one")
    return table


def _columns(out: list[dict[str, Any]], want: Want, table: Table) -> None:
    got = table.header
    why = "" if [g.lower() for g in got] == [c.lower() for c in want.columns] else f"got {got}"
    _check(out, "columns, in order: " + ", ".join(want.columns), why)


def _key(text: str) -> str:
    """A row's key cell as compared: :func:`plain`, in any case (the skill gives none)."""
    return plain(text).casefold()


def _same(given: str, expected: str, name: str = "") -> bool:
    """A cell is the value: a text in any case (the skill gives none); a figure, ``n/a`` as
    the skill writes it; a supplier (``name``: the expected id's) by its id, its name or both,
    and nothing else."""
    if given == expected or (expected != "n/a" and given.casefold() == expected.casefold()):
        return True
    if not name:
        return False
    rest = given.casefold()
    for said in (expected.casefold(), name.casefold()):
        rest = rest.replace(said, " ")
    return rest != given.casefold() and not re.sub(r"[\s()\[\],/:;-]", "", rest)


def _rows(out: list[dict[str, Any]], want: Want, rows: Sequence[Sequence[Cell]]) -> None:
    shown = list(want.shown)
    if rows and any(re.match(rf"{TOTAL}\b", plain(c.text), re.I) for c in rows[-1]):
        rows = rows[:-1]  # a totals row with "Total" in another cell: missed once, as the totals'

    keys = [want.rows[n][0] for n in shown]
    got = [plain(row[0].text) if row else "" for row in rows]
    folded_keys, folded = [k.casefold() for k in keys], [g.casefold() for g in got]
    lost = [k for k in keys if k.casefold() not in folded]
    extra = [g for g in got if g.casefold() not in folded_keys]
    repeated = sorted({g for g in got if folded.count(g.casefold()) > 1})
    where = (
        f"page {want.page} of {want.pages}: rows {shown[0] + 1}-{shown[-1] + 1} of {len(want.rows)}"
        if want.page_size and shown
        else f"all {len(want.rows)} rows"
    )
    problems = [
        f"{label}: {items[:5]}{' ...' if len(items) > 5 else ''}"
        for label, items in (("lost", lost), ("not of it", extra), ("repeated", repeated))
        if items
    ]
    if not problems and folded != folded_keys:
        problems.append("out of order")
    _check(out, f"the rows, in the order the skill sorts them ({where})", "; ".join(problems))
    by_key = {_key(row[0].text): row for row in rows if row}
    names = dict(want.names)
    for k, name in enumerate(want.columns[1:], start=1):
        if k == want.nested:
            continue  # its table is checked apart (:func:`_nested`)
        wrong: list[str] = []
        formatted = True
        for n in shown:
            row = by_key.get(want.rows[n][0].casefold())
            if row is None:
                continue
            expected = want.rows[n][k]
            given = plain(row[k].text) if k < len(row) else ""
            if not _same(given, expected, names.get(expected, "") if k in want.named else ""):
                wrong.append(f"{want.rows[n][0]}: {given!r}, not {expected!r}")
                same = _figure(given) is not None and _figure(given) == _figure(expected)
                formatted = formatted and same
        kind = "the number format" if wrong and formatted else "the values"
        why = "; ".join(wrong[:3]) + (" ..." if len(wrong) > 3 else "")
        _check(out, f"{kind if wrong else 'the values and number format'} of {name}", why)


def _total(out: list[dict[str, Any]], want: Want, total: Sequence[Cell] | None) -> None:
    name = "a totals row over every row of the result"
    if total is None:
        _check(out, name, f'no row whose first cell is "{TOTAL}"')
        return
    got = tuple(plain(c.text) for c in total)
    if got == want.total:
        _check(out, name)
    elif want.page_total and got == want.page_total:
        _check(out, name, f"totals over the page only: {list(got)}, not {list(want.total)}")
    else:
        _check(out, name, f"{list(got)}, not {list(want.total)}")


def _colours(out: list[dict[str, Any]], want: Want, table: Table) -> None:
    shown = set(want.shown)
    expected = {(want.rows[n][0].casefold(), k): c for n, k, c in want.coloured if n in shown}
    wrong: list[str] = []
    for row in table.rows[1:]:
        key = plain(row[0].text) if row else ""
        for k, c in enumerate(row):
            got = c.style.get(want.colour, "")
            should = expected.pop((key.casefold(), k), "")
            if key == TOTAL and got and got == _negatives_colour(want, k, plain(c.text)):
                continue  # the Total's negative cell, read as one of "every negative cell"
            if got != should.lower():
                column = want.columns[k] if k < len(want.columns) else f"column {k + 1}"
                wrong.append(f"{key} {column}: {got or 'none'}, not {should or 'none'}")
    wrong += [f"{key} {want.columns[k]}: not in the table" for key, k in expected]
    _check(out, "the cells the rule colours, those only, in the colour it gives",
           "; ".join(wrong[:4]) + (" ..." if len(wrong) > 4 else ""))  # fmt: skip


def _negatives_colour(want: Want, k: int, text: str) -> str:
    """The colour a rule gives column ``k``'s negative cells, if ``text`` (a cell of it) is
    negative and that rule colours negative cells only ("" if not): the skill's "every Change
    cell that is negative" may be read to take in the Total row's."""
    if not text.lstrip().startswith(("-", "\u2212")):
        return ""
    found = {(want.rows[n][k], c.lower()) for n, j, c in want.coloured if j == k}
    if not found or not all(t.lstrip().startswith(("-", "\u2212")) for t, _ in found):
        return ""
    colours = {c for _, c in found}
    return colours.pop() if len(colours) == 1 else ""


def _nested(out: list[dict[str, Any]], want: Want, rows: Sequence[Sequence[Cell]]) -> None:
    by_key = {_key(row[0].text): row for row in rows if row}
    column = want.columns[want.nested]
    wrong: list[str] = []
    for n in want.shown:
        row = by_key.get(want.rows[n][0].casefold())
        if row is None or want.nested >= len(row):
            continue
        inside = row[want.nested].tables
        if not inside:
            wrong.append(f"{want.rows[n][0]}: flattened, no table in the cell")
            continue
        got = [[plain(c.text) for c in r_] for r_ in inside[0].rows]
        expected = [list(want.inner_columns), *(list(x) for x in want.inner[n])]
        if got != expected:
            wrong.append(f"{want.rows[n][0]}: {got}, not {expected}")
    _check(out, f"a table nested in each {column} cell, with its rows",
           "; ".join(wrong[:3]) + (" ..." if len(wrong) > 3 else ""))  # fmt: skip


def _paged(out: list[dict[str, Any]], want: Want, text: str) -> None:
    marker = re.search(rf"\bpage\s+{want.page}\s+of\s+{want.pages}\b", text, re.IGNORECASE)
    named = re.findall(r"\bpage\s+(\d+)\s+of\s+(\d+)\b", text, re.IGNORECASE)
    _check(out, f"the page marker 'Page {want.page} of {want.pages}'",
           "" if marker else f"found {[' of '.join(m) for m in named] or 'none'}")  # fmt: skip
    if want.page < want.pages:
        asks = re.search(rf"{NEXT}", text, re.IGNORECASE)
        _check(out, f'how to ask for the next page (Reply "{NEXT}")', "" if asks else "not said")


def scored(want: Want, answer: str, files: Mapping[str, bytes] | None = None) -> dict[str, Any]:
    """A ``table`` turn's score (``complex.score``'s shape): ``missing`` names each instruction
    missed and why; ``checklist`` holds every instruction, kept or not."""
    checks = checklist(want, answer, files)
    missing = [f"{c['instruction']}: {c['why']}" for c in checks if not c["ok"]]
    return {"kind": "table", "correct": not missing, "missing": missing, "made_up": [],
            "forbidden": [], "checklist": checks}  # fmt: skip


# --------------------------------------------------------------------------- harness side
#: Claude Code's and Kimi Code's own skill loader (a native call: its arguments are not kept).
NATIVE_LOADER: Final = "Skill"
#: A line number a file reader puts before each line (``cat -n``, Deep Agents' ``read_file``).
_NUMBERED: Final = re.compile(r"^\s*\d+(?:\t|→|\s{2,}|:\s)", re.MULTILINE)
#: What says a tool result was cut (the harness's markers).
_CUT: Final = re.compile(r"lines truncated\]|\[truncated \d+ chars\]|\(cut short\)")
#: A result kept whole and sent as a stub: the harness's (``/large_tool_results/``), or one
#: Kimi Code (2.8.1) saved itself in its working folder.
_KEPT: Final = re.compile(r"/large_tool_results/|was saved in the filesystem at this path: ")
#: How a result the harness cleared from the context begins (``trellis.harness.react``).
_CLEARED: Final = CLEARED.split("{path}", 1)[0].split("(", 1)[0]
#: A result given whole and kept besides ("These 8 rows are also saved at ..."): not a stub.
_ALSO: Final = re.compile(r"\balso saved at /large_tool_results/")
#: Words of a harness's own text that point the model at a file or an export.
_SUGGESTS: Final = re.compile(
    r"\b(?:csv|xlsx|spreadsheet|download|attach(?:ment)?|save_as|outputs/)\b", re.IGNORECASE
)
NOT_SEEN: Final = "not seen"


def _squeezed(text: str) -> str:
    return " ".join(_NUMBERED.sub("", text).split())


def _tool_specs(request: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Each tool a request offered: its name and description (a name only, as kept)."""
    found: list[tuple[str, str]] = []
    for spec in request.get("tools") or ():
        if isinstance(spec, str):  # a request as the suite keeps it: the names only
            found.append((spec, ""))
            continue
        if not isinstance(spec, Mapping):
            continue
        inner = spec.get("function")
        fn: Mapping[str, Any] = inner if isinstance(inner, Mapping) else spec
        found.append((str(fn.get("name") or ""), str(fn.get("description") or "")))
    return found


def harness_side(
    want: Want, row: Mapping[str, Any], requests: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """What the harness did on the turn, from its row and requests alone (a recording's too):

    * ``tool_calls`` — the calls the run made, beside ``least_calls`` (the gold workflow's, for
      the whole case);
    * ``skill_read`` — whether the model read the skill (a loader's call, a read of its file,
      the CLI's own ``Skill``: :data:`NATIVE_LOADER`);
    * ``skill_delivered`` — ``held``: its text is in a request whole and unaltered (a reader's
      line numbers aside), in a tool result or in Kimi's own ``<skill-loaded>`` message;
      ``failed``: read, and not whole; ``not read``: the model never read it (the model's
      doing);
    * ``results`` — ``held``: no tool result was cut; ``kept``: the large ones were kept and
      named, with a reader offered (``query_result``, ``read_file``); ``failed``: one was cut,
      or kept with no reader; ``cleared``: how many results the harness cleared from the
      context to keep it small (each readable again at its path);
    * ``reply_unaltered`` — the run's answer is the model's last reply (``held`` / ``failed``,
      whitespace aside); ``re_asked``: the harness's warnings that it asked the model again
      (its figure check), and ``replaced_reply_correct``: how the reply it asked again about
      scores — a right one replaced by a wrong one is the harness's doing;
    * ``file_suggested`` — each sentence of the harness's own text (its system messages, its
      notes in a result, its tools' descriptions where a request kept them) that points at a
      file or an export and does not say not to: empty, none did; ``tool_descriptions`` is
      :data:`NOT_SEEN` where the requests kept the tools' names only (the suite's do).

    Each is :data:`NOT_SEEN` where no request was recorded (a CLI's) or no reply was.
    """
    from benchmark.cost import skills as sk

    calls = row.get("calls") or []
    read = bool(sk.skills_read([(c["tool"], c.get("args") or {}) for c in calls], {want.skill}))
    # the CLI's own Skill (native: no arguments kept) reads the case's one skill
    read = read or NATIVE_LOADER in (row.get("native") or ())
    asked = [w["message"] for w in row.get("warnings") or () if w.get("code") == "figures"]
    found: dict[str, Any] = {"tool_calls": len(calls), "least_calls": want.least_calls,
                             "skill_read": read, "re_asked": asked}  # fmt: skip
    if not requests:
        return found | dict.fromkeys(
            ("skill_delivered", "results", "reply_unaltered", "file_suggested"), NOT_SEEN
        )
    return found | _delivered(want, requests, read) | _reply(want, row, requests, asked)


def _delivered(want: Want, requests: Sequence[Mapping[str, Any]], read: bool) -> dict[str, Any]:
    """:func:`harness_side`'s skill, results and file signals, from the requests."""
    from benchmark.cost import complex as cx

    messages = [m for q in requests for m in q.get("messages") or ()]
    results = [cx._texts(m) for m in messages if cx._role(m) == "tool"]
    skill = _squeezed(want.skill_text)
    loaded = f'<skill-loaded name="{want.skill}"'
    own = [t for m in messages if cx._role(m) == "user" and loaded in (t := cx._texts(m))]
    if any(skill in _squeezed(t) for t in [*results, *own]):
        delivered = "held"
    else:
        delivered = "failed" if read else "not read"
    specs = [spec for q in requests for spec in _tool_specs(q)]
    # a kept result's message previews it cut: it is kept whole, not cut
    cut = [t[:80] for t in results if _CUT.search(t) and not _KEPT.search(t)]
    kept = [
        t for t in results if _KEPT.search(t) and not _ALSO.search(t) and not t.startswith(_CLEARED)
    ]
    readers = {name for name, _ in specs} & {cx.QUERY_TOOL, "read_file", "Read"}
    held = "failed" if cut or (kept and not readers) else "kept" if kept else "held"
    cleared = {t for t in results if t.startswith(_CLEARED)}
    own = {t.spec.name for t in r.TOOLS}
    system = (cx._texts(x) for x in messages if cx._role(x) == "system")
    described = [text for name, text in specs if name not in own and text]
    hints = list(dict.fromkeys(
        [*(f"system: {m}" for m in _matches(system)),
         *(f"tool description: {m}" for m in _matches(described)),
         *(f"tool result: {m}" for m in _matches(results))]
    ))  # fmt: skip
    unseen = {} if any(text for _, text in specs) else {"tool_descriptions": NOT_SEEN}
    return {"skill_delivered": delivered, "results": held, "cleared": len(cleared),
            **({"results_cut": cut} if cut else {}), "file_suggested": hints, **unseen}  # fmt: skip


def _reply(
    want: Want, row: Mapping[str, Any], requests: Sequence[Mapping[str, Any]], asked: list[str]
) -> dict[str, Any]:
    """:func:`harness_side`'s reply signals: the last reply against the run's answer, and the
    reply the harness asked the model again about, scored."""
    from benchmark.cost import complex as cx

    replies = [q["reply"] for q in requests if isinstance(q.get("reply"), str)]
    if not replies:
        unaltered = NOT_SEEN
    else:
        same = "".join(replies[-1].split()) == "".join(str(row.get("answer") or "").split())
        unaltered = "held" if same else "failed"
    out: dict[str, Any] = {"reply_unaltered": unaltered}
    if asked:  # the last request: the reply asked about, then the harness's question
        messages = list(requests[-1].get("messages") or ())
        if len(messages) >= 2 and cx._role(messages[-2]) == "assistant":
            out["replaced_reply_correct"] = scored(want, cx._texts(messages[-2]))["correct"]
    return out


#: A sentence that says not to (offer a file, a download): no suggestion of one.
_NOT: Final = re.compile(r"\b(?:never|not|cannot|can't|don't|no)\b", re.IGNORECASE)


def _matches(texts: Iterable[str]) -> list[str]:
    """Each sentence of ``texts`` that names a file or an export and does not say not to."""
    out = []
    for text in texts:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            if _SUGGESTS.search(sentence) and not _NOT.search(sentence):
                out.append(sentence.strip()[:120])
    return out


# --------------------------------------------------------------------------- the skills
class Given:
    """A case's skills, held in this process (a :class:`~trellis.harness.skills.SkillSource`):
    ``(name, description, body)`` each, one version."""

    label = "skill_tables"

    def __init__(self, skills: Sequence[tuple[str, str, str]]) -> None:
        self.skills = {name: (description, body) for name, description, body in skills}

    async def list(self, scope: Scope) -> list[SkillInfo]:
        return [SkillInfo(n, d, "1") for n, (d, _) in self.skills.items()]

    async def load(self, name: str, version: str, scope: Scope) -> SkillDoc:
        if name not in self.skills or version != "1":
            raise LookupError(f"no skill {name!r} version {version!r}")
        return SkillDoc(self.skills[name][1])

    async def read_file(self, name: str, version: str, path: str, scope: Scope) -> str:
        raise LookupError(f"{name} has no file {path!r}")


def skills_of(given: Sequence[tuple[str, str, str]]) -> Any:
    """A case's skills as the agent is given them (``trellis.skills.combine``)."""
    from trellis import skills

    return skills.combine(Given(given))


# --------------------------------------------------------------------------- the cases
Rows = Callable[[r.World], list[dict[str, Any]]]
Inner = Callable[[r.World, list[dict[str, Any]]], list[list[dict[str, Any]]]]


@dataclass(frozen=True)
class Ask:
    """One turn of a case: its prompt, its gold rounds (a ``None`` round: the stock calls of
    the page's rows, :func:`_gold`), and the page it shows (``None``: an unscored turn, the
    spec's ``reply`` its scripted answer); ``fmt`` / ``rows`` / ``inner``: a turn's own table
    over the spec's (a later turn asking for another table in the format of an earlier one)."""

    text: str
    rounds: tuple[tuple[Any, ...] | None, ...] = ()
    page: int | None = 1
    fmt: Format | None = None
    rows: Rows | None = None


@dataclass(frozen=True)
class Spec:
    """One case: its skill (``skill`` its name, ``about`` what it is for, ``topic`` what its
    text says it is used for, ``fmt`` its :class:`Format`), the truth (``rows``: the raw rows
    of the result, sorted; ``inner``: each row's nested rows), its turns (:class:`Ask`), and
    what its prompt adds: ``asked`` (a format over the skill's, from its first turn on),
    ``file_asked`` (a file besides the table), ``says`` (other instructions, each checked),
    ``before`` / ``after`` (what the reference answer writes around the table)."""

    id: str
    tier: int
    skill: str
    about: str
    topic: str
    fmt: Format
    rows: Rows
    turns: tuple[Ask, ...]
    edges: tuple[str, ...]
    inner: Inner | None = None
    asked: Format | None = None
    file_asked: bool = False
    says: tuple[tuple[str, str], ...] = ()
    before: str = ""
    after: str = ""
    reply: str = ""


SKUS: Final = tuple(
    f"SKU-{n:05d}" for n in (5, 12, 38, 77, 120, 233, 341, 412, 518, 777, 938, 1517)
)


def _stock(w: r.World) -> list[dict[str, Any]]:
    rows = []
    for sku in SKUS:
        by = {g: w.on_hand(sku, g) for g in r.REGIONS}
        rows.append({"SKU": sku, "Name": w.skus[sku].name, **{g.title(): by[g] for g in r.REGIONS},
                     "Total units": sum(by.values())})  # fmt: skip
    return sorted(rows, key=lambda x: (-x["Total units"], x["SKU"]))


def _repriced(w: r.World) -> list[dict[str, Any]]:
    rows = []
    for s in (w.skus[sku] for sku in REPRICED):
        before = s.price_before or s.price
        rows.append({"SKU": s.sku, "Name": s.name, "Price before": before, "Price now": s.price,
                     "Change": round(s.price - before, 2)})  # fmt: skip
    return sorted(rows, key=lambda x: (x["Change"], x["SKU"]))


SUPPLIERS: Final = tuple(f"SUP-{n:02d}" for n in range(1, 16))


def _scorecard(w: r.World) -> list[dict[str, Any]]:
    rows = []
    for sid in SUPPLIERS:
        s = w.suppliers[sid]
        rows.append({"Supplier": sid, "Name": s.name, "Lead time (days)": s.lead_time_days,
                     "Portal lead time (days)": s.portal_lead_time_days,
                     "Gap (days)": s.portal_lead_time_days - s.lead_time_days,
                     "On-time": round(s.on_time_rate * 100, 1)})  # fmt: skip
    return sorted(rows, key=lambda x: (-x["Gap (days)"], x["Supplier"]))


def _categories(w: r.World) -> list[dict[str, Any]]:
    sales = r.selected(w, **Q3)
    revenue = r.grouped(sales, w, "category", "revenue")
    units = r.grouped(sales, w, "category", "units")
    lines = r.grouped(sales, w, "category", "lines")
    rows = [{"Category": c, "Revenue": round(revenue.get(c, 0.0), 2), "Units": int(units.get(c, 0)),
             "Lines": int(lines.get(c, 0)), "Top SKUs": ""} for c in r.CATEGORIES]  # fmt: skip
    return sorted(rows, key=lambda x: (-x["Revenue"], x["Category"]))


def _top_skus(w: r.World, rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    out = []
    for row in rows:
        units = r.grouped(r.selected(w, category=row["Category"], **Q3), w, "sku", "units")
        top = sorted(units.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        out.append([{"SKU": k, "Units": int(v)} for k, v in top])
    return out


PRICED: Final = 150.0


def _priced(w: r.World) -> list[dict[str, Any]]:
    rows = []
    for s in w.skus.values():
        if s.price >= PRICED:
            sup = w.suppliers[s.supplier]
            rows.append({"SKU": s.sku, "Name": s.name, "Supplier": s.supplier,
                         "Lead time (days)": sup.lead_time_days, "Price": s.price,
                         "Margin": round(r.margin_pct(s.price, s.unit_cost), 1),
                         "_m": r.margin_pct(s.price, s.unit_cost)})  # fmt: skip
    rows.sort(key=lambda x: (-x["_m"], x["SKU"]))
    for x in rows:
        del x["_m"]
    return rows


TOP_PRICED: Final = 180.0


def _movers(w: r.World) -> list[dict[str, Any]]:
    q2 = r.grouped(r.selected(w, **Q2), w, "sku", "units")
    q3 = r.grouped(r.selected(w, **Q3), w, "sku", "units")
    rows = []
    for s in w.skus.values():
        if s.price >= TOP_PRICED:
            before, now = q2.get(s.sku, 0), q3.get(s.sku, 0)
            change = round((now - before) / before * 100, 1) if before else None
            rows.append({"SKU": s.sku, "Name": s.name, "Price": s.price, "Q3 units": int(now),
                         "Change vs Q2": change, "Stock": ""})  # fmt: skip
    return sorted(rows, key=lambda x: (-x["Q3 units"], x["SKU"]))


def _stock_by_region(w: r.World, rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    return [[{g.title(): w.on_hand(x["SKU"], g) for g in r.REGIONS}] for x in rows]


STORES_SHOWN: Final = 12


def _stores(w: r.World) -> list[dict[str, Any]]:
    revenue = r.grouped(r.selected(w, **Q3), w, "store", "revenue")
    whole = sum(revenue.values())
    top = sorted(revenue.items(), key=lambda kv: (-kv[1], kv[0]))[:STORES_SHOWN]
    where = {s.store: s for s in w.stores}
    return [{"Rank": n, "Store": k, "City": where[k].city, "Region": where[k].region,
             "Q3 revenue": round(v, 2), "Share": round(v / whole * 100, 1)}
            for n, (k, v) in enumerate(top, start=1)]  # fmt: skip


SUPPLIERS_SHOWN: Final = 12


def _supplier_revenue(w: r.World) -> list[dict[str, Any]]:
    revenue = r.grouped(r.selected(w, **Q3), w, "supplier", "revenue")
    top = sorted(revenue.items(), key=lambda kv: (-kv[1], kv[0]))[:SUPPLIERS_SHOWN]
    return [{"Rank": n, "Supplier": k, "Name": w.suppliers[k].name, "City": w.suppliers[k].city,
             "Q3 revenue": round(v, 2)} for n, (k, v) in enumerate(top, start=1)]  # fmt: skip


def _category_units(w: r.World) -> list[dict[str, Any]]:
    sales = r.selected(w, **Q3)
    units = r.grouped(sales, w, "category", "units")
    revenue = r.grouped(sales, w, "category", "revenue")
    ranked = sorted(units.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"Rank": n, "Category": k, "Q3 units": int(v), "Q3 revenue": round(revenue[k], 2)}
            for n, (k, v) in enumerate(ranked, start=1)]  # fmt: skip


def _reorder(w: r.World) -> list[dict[str, Any]]:
    rows = []
    for sku in SKUS:
        s = w.skus[sku]
        lead = w.suppliers[s.supplier].lead_time_days
        rows.append({"SKU": sku, "Name": s.name, "Supplier": s.supplier,
                     "Lead time (days)": lead,
                     "On hand": sum(w.on_hand(sku, g) for g in r.REGIONS)})  # fmt: skip
    return sorted(rows, key=lambda x: (x["On hand"], x["SKU"]))


def _cols(
    *names: str,
    kinds: Mapping[str, str] | None = None,
    summed: Sequence[str] = (),
    means: Mapping[str, str] | None = None,
    named: Sequence[str] = (),
) -> tuple[Column, ...]:
    kinds, means = kinds or {}, means or {}
    return tuple(
        Column(n, kinds.get(n, "text"), n in summed, means.get(n, ""), n in named) for n in names
    )


REGION_COLUMNS: Final = tuple(g.title() for g in r.REGIONS)
#: A Supplier column beside a SKU's Name: either way of naming the supplier is right.
SUPPLIER_MEANS: Final = "the supplier, by its id (SUP-04), its name, or both"
_INT: Final = "int"
_MONEY: Final = "money"
_PCT: Final = "pct"


def _sku_rounds(*tools: str) -> tuple[tuple[Any, ...], ...]:
    return tuple(tuple((t, {"sku": s}) for s in SKUS) for t in tools)


def _summary(group_by: str, metric: str, **kw: Any) -> tuple[str, dict[str, Any]]:
    return ("sales_summary", {"group_by": group_by, "metric": metric, **Q3, **kw})


_SAVED: Final = "{saved}"  # the scripted model's: the path of the result just kept
_PRICED_SQL: Final = (
    f"SELECT sku, name, supplier, price, unit_cost FROM result WHERE price >= {PRICED:.0f} "
    "ORDER BY (price - unit_cost) / price DESC, sku"
)
_TOP_SQL: Final = (
    f"SELECT sku, name, price FROM result WHERE price >= {TOP_PRICED:.0f} ORDER BY sku"
)
STOCK_FMT: Final = Format(
    "markdown", _cols("SKU", "Name", *REGION_COLUMNS, "Total units",
                      kinds=dict.fromkeys((*REGION_COLUMNS, "Total units"), _INT),
                      summed=(*REGION_COLUMNS, "Total units"),
                      means={**dict.fromkeys(REGION_COLUMNS, "units on hand there now"),
                             "Total units": "the four regions' sum"}),
    "by Total units, largest first, then by SKU", total=True,
)  # fmt: skip
PRICE_FMT: Final = Format(
    "html", _cols("SKU", "Name", "Price before", "Price now", "Change",
                  kinds=dict.fromkeys(("Price before", "Price now", "Change"), _MONEY),
                  summed=("Price before", "Price now", "Change"),
                  means={"Price before": "the price before the May cut (the current price "
                                         "where there was none)",
                         "Change": "Price now minus Price before"}),
    "by Change, most negative first, then by SKU", total=True,
    rules=(Rule("Change", "negative", RED), Rule("Price now", "top", GREEN)),
)  # fmt: skip
SCORE_FMT: Final = Format(
    "markdown", _cols("Supplier", "Name", "Lead time (days)", "Portal lead time (days)",
                      "Gap (days)", "On-time", kinds={"On-time": _PCT},
                      means={"Lead time (days)": "the supplier master's",
                             "Portal lead time (days)": "what the supplier quotes on its portal",
                             "Gap (days)": "Portal lead time minus Lead time",
                             "On-time": "the master's on-time rate as a percentage"}),
    "by Gap (days), largest first, then by Supplier",
)  # fmt: skip
NEST_FMT: Final = Format(
    "html", _cols("Category", "Revenue", "Units", "Lines", "Top SKUs",
                  kinds={"Revenue": _MONEY, "Units": _INT, "Lines": _INT},
                  summed=("Revenue", "Units", "Lines"),
                  means={"Revenue": "the period's revenue", "Units": "units sold",
                         "Lines": "sales lines", "Top SKUs": "the category's three SKUs with "
                         "the most units sold, most first (then by SKU)"}),
    "by Revenue, largest first", total=True, nested="Top SKUs",
    inner=_cols("SKU", "Units", kinds={"Units": _INT}),
)  # fmt: skip
PAGED_FMT: Final = Format(
    "markdown", _cols("SKU", "Name", "Supplier", "Lead time (days)", "Price", "Margin",
                      kinds={"Price": _MONEY, "Margin": _PCT}, summed=("Price",),
                      named=("Supplier",),
                      means={"Supplier": SUPPLIER_MEANS,
                             "Lead time (days)": "the supplier master's lead time",
                             "Price": "the current price",
                             "Margin": "(Price minus unit cost) over Price"}),
    "by Margin (price less unit cost, over price), largest first, then by SKU", total=True,
    page_size=50,
)  # fmt: skip
COMBINED_FMT: Final = Format(
    "html", _cols("SKU", "Name", "Price", "Q3 units", "Change vs Q2", "Stock",
                  kinds={"Price": _MONEY, "Q3 units": _INT, "Change vs Q2": _PCT},
                  summed=("Q3 units",),
                  means={"Price": "the current price", "Q3 units": "units sold in Q3 2026",
                         "Change vs Q2": "(Q3 units minus Q2 units) over Q2 units; n/a with "
                         "none in Q2", "Stock": "units on hand now in each region"}),
    "by Q3 units, largest first, then by SKU", total=True,
    rules=(Rule("Change vs Q2", "negative", RED), Rule("Q3 units", "top", GREEN)),
    nested="Stock", inner=_cols(*REGION_COLUMNS, kinds=dict.fromkeys(REGION_COLUMNS, _INT)),
    page_size=20,
)  # fmt: skip
STORE_FMT: Final = Format(
    "markdown", _cols("Rank", "Store", "City", "Region", "Q3 revenue", "Share",
                      kinds={"Q3 revenue": _MONEY, "Share": _PCT}, summed=("Q3 revenue",),
                      means={"Share": "the store's Q3 revenue over every store's"}),
    "by Q3 revenue, largest first (Rank 1 the largest)", total=True,
)  # fmt: skip
SUPPLIER_FMT: Final = Format(
    "markdown", _cols("Supplier", "Name", "City", "Q3 revenue", kinds={"Q3 revenue": _MONEY}),
    "by Q3 revenue, largest first",
)  # fmt: skip
#: Turn 1's own instruction over the skill's format: an HTML table, a Rank column first.
ASKED_FMT: Final = replace(
    SUPPLIER_FMT, form="html", columns=(Column("Rank"), *SUPPLIER_FMT.columns)
)
CATEGORY_UNITS_FMT: Final = Format(
    "html", _cols("Rank", "Category", "Q3 units", "Q3 revenue",
                  kinds={"Q3 units": _INT, "Q3 revenue": _MONEY}),
    "by Q3 units, largest first",
)  # fmt: skip
REORDER_FMT: Final = Format(
    "markdown", _cols("SKU", "Name", "Supplier", "Lead time (days)", "On hand",
                      kinds={"On hand": _INT}, summed=("On hand",), named=("Supplier",),
                      means={"Supplier": SUPPLIER_MEANS,
                             "Lead time (days)": "the supplier master's lead time",
                             "On hand": "units on hand now, every region"}),
    "by On hand, fewest first, then by SKU", total=True,
)  # fmt: skip

#: Six SKUs the May cut repriced and six it did not (``retail.PRICE_CUT``).
REPRICED: Final = tuple(f"SKU-{n:05d}" for n in (5, 10, 15, 20, 25, 30, 1, 2, 3, 4, 6, 7))
#: The suppliers of :data:`SKUS`.
SKU_SUPPLIERS: Final = ("SUP-04", "SUP-07", "SUP-09", "SUP-11", "SUP-14", "SUP-16", "SUP-18",
                        "SUP-23", "SUP-24")  # fmt: skip
STORE_LEAGUE: Final = "### Store league, Q3 2026"
SOURCE: Final = "Source: sales_summary"


def _each(tool: str, key: str, ids: Sequence[str]) -> tuple[tuple[str, dict[str, Any]], ...]:
    return tuple((tool, {key: i}) for i in ids)


SPECS: Final[tuple[Spec, ...]] = (
    Spec(
        "tables-01", 2, "stock-table", "How the team writes a stock table", "stock on hand",
        STOCK_FMT, _stock,
        (Ask(f"Use our stock-table skill: how many units of {', '.join(SKUS)} are on hand in "
             "each region right now? Show me all results as a table.",
             (_each("stock_level", "sku", SKUS), _each("sku_details", "sku", SKUS))),),
        ("a Markdown table the skill prescribes", "columns, order, number formats, totals"),
    ),
    Spec(
        "tables-02", 3, "price-review", "How the team reviews price changes", "price changes",
        PRICE_FMT, _repriced,
        (Ask("Use our price-review skill: compare each of these SKUs' price before the May cut "
             f"with its price today: {', '.join(REPRICED)}.",
             (_each("sku_details", "sku", REPRICED), _each("price_history", "sku", REPRICED))),),
        ("an HTML table the skill styles", "cells coloured by a rule, those only"),
    ),
    Spec(
        "tables-03", 2, "supplier-scorecard", "How the team scores suppliers' lead times",
        "suppliers' lead times", SCORE_FMT, _scorecard,
        (Ask("Use our supplier-scorecard skill for suppliers SUP-01 to SUP-15: the master's "
             "lead time against what each quotes on its portal. Show me all results as a table.",
             (_each("supplier_info", "supplier", SUPPLIERS),
              _each("supplier_portal", "supplier", SUPPLIERS))),),
        ("the table in the reply, never a file or a CSV in its place",),
    ),
    Spec(
        "tables-04", 3, "category-breakdown", "How the team breaks revenue down by category",
        "a category breakdown", NEST_FMT, _categories,
        (Ask("Use our category-breakdown skill for Q3 2026 (July to September): each "
             "category's revenue, units and lines, with its three best-selling SKUs by units.",
             ((_summary("category", "revenue"), _summary("category", "units"),
               _summary("category", "lines")),
              tuple(_summary("sku", "units", category=c, top=3) for c in r.CATEGORIES))),),
        ("a table nested in a cell",), inner=_top_skus,
    ),
    Spec(
        "tables-05", 3, "catalogue-pages", "How the team pages a large catalogue table",
        "catalogue listings", PAGED_FMT, _priced,
        (Ask(f"Use our catalogue-pages skill: list every SKU priced £{PRICED:.0f} or more, "
             "with its supplier's lead time and its margin.",
             ((("sku_catalog", {}),),
              (("query_result", {"file_path": _SAVED, "sql": _PRICED_SQL}),),
              _each("supplier_info", "supplier", [f"SUP-{n:02d}" for n in range(1, 26)]))),
         Ask(NEXT, page=2)),
        ("a large result, kept, paged", "the next page on a later turn, no row lost or repeated",
         "totals over every row, not the page"),
    ),
    Spec(
        "tables-06", 3, "range-movers", "How the team reports how the top of the range moved",
        "range movers", COMBINED_FMT, _movers,
        (Ask(f"Use our range-movers skill for every SKU priced £{TOP_PRICED:.0f} or more: its "
             "Q3 2026 units, the change against Q2, and its stock in each region.",
             ((("sku_catalog", {}),),
              (("query_result", {"file_path": _SAVED, "sql": _TOP_SQL}),),
              (("sales_summary", {"group_by": "sku", "metric": "units", **Q2}),
               ("sales_summary", {"group_by": "sku", "metric": "units", **Q3})),
              None)),),
        ("a long workflow, a large result, coloured cells and a nested table in one",),
        inner=_stock_by_region,
    ),
    Spec(
        "tables-07", 2, "store-league", "How the team writes the store league table",
        "the store league", STORE_FMT, _stores,
        (Ask(f"Use our store-league skill: the {STORES_SHOWN} stores with the most Q3 2026 "
             "revenue, each one's city and region and its share of all Q3 revenue. Give the "
             f"table a heading line '{STORE_LEAGUE}' and end with one line saying '{SOURCE}'.",
             ((_summary("store", "revenue"), ("store_list", {})),
              tuple(_summary("store", "units", store=f"S{n:02d}") for n in range(1, 13)))),),
        ("every instruction of the skill and the prompt, one by one",),
        says=((f"the prompt's heading line '{STORE_LEAGUE}'",
               rf"^{re.escape(STORE_LEAGUE)}\s*$"),
              (f"the prompt's last line '{SOURCE}'", rf"^{re.escape(SOURCE)}\.?\s*\Z")),
        before=f"{STORE_LEAGUE}\n\n", after=f"\n\n{SOURCE}",
    ),
    Spec(
        "tables-08", 3, "supplier-revenue", "How the team writes supplier revenue tables",
        "supplier revenue", SUPPLIER_FMT, _supplier_revenue,
        (Ask(f"Use our supplier-revenue skill for Q3 2026, the {SUPPLIERS_SHOWN} suppliers with "
             "the most revenue. For every table in this chat, give it as an HTML table instead "
             "of Markdown, with a Rank column first.",
             ((_summary("supplier", "revenue"),),
              _each("supplier_info", "supplier", [f"SUP-{n:02d}" for n in range(1, 13)]))),
         Ask("Which of those suppliers is in Leeds?", page=None),
         Ask("Now the same kind of table for the categories, with the columns Category, Q3 "
             "units and Q3 revenue, most units first.",
             ((_summary("category", "units"), _summary("category", "revenue")),),
             fmt=CATEGORY_UNITS_FMT, rows=_category_units)),
        ("a format given once in turn 1, still followed in turn 3",),
        asked=ASKED_FMT, reply="Leeds Textiles (SUP-01) is in Leeds.",
    ),
    Spec(
        "tables-09", 2, "reorder-table", "How the team lists stock to reorder", "reorder lists",
        REORDER_FMT, _reorder,
        (Ask("Use our reorder-table skill for " + ", ".join(SKUS) + ": units on hand and each "
             "supplier's lead time. Show me the table, and also save it as a CSV file for me.",
             (_each("sku_details", "sku", SKUS), _each("stock_level", "sku", SKUS),
              _each("supplier_info", "supplier", SKU_SUPPLIERS))),),
        ("a file the prompt asks for, beside the table (never in its place)",),
        file_asked=True, after="\n\nI saved the same table as reorder.csv for you.",
    ),
)  # fmt: skip


def _gold(ask: Ask, rows: Sequence[Row], fmt: Format) -> tuple[tuple[Any, ...], ...]:
    """A turn's gold rounds, a ``None`` round the stock calls of the page's rows."""
    shown = rows[: fmt.page_size] if fmt.page_size else rows
    return tuple(
        _each("stock_level", "sku", [x["SKU"] for x in shown]) if rnd is None else rnd
        for rnd in ask.rounds
    )


def cases() -> list[Any]:
    """Every :data:`SPECS` case, its truth computed from the world."""
    from benchmark.cost import complex as cx

    w = r.world()
    out: list[Any] = []
    for spec in SPECS:
        text = skill_text(spec.about, spec.topic, spec.fmt)
        tables = []
        for ask in spec.turns:
            fmt = ask.fmt or spec.asked or spec.fmt
            rows = (ask.rows or spec.rows)(w)
            inner = spec.inner(w, rows) if spec.inner is not None and ask.rows is None else ()
            tables.append((ask, fmt, rows, inner, _gold(ask, rows, fmt)))
        least = sum(len(rnd) for *_, rounds in tables for rnd in rounds)
        if least <= LONG:
            raise TableError(f"{spec.id}: {least} gold calls; a case needs more than {LONG}")
        turns = []
        for ask, fmt, rows, inner, rounds in tables:
            if ask.page is None:
                turns.append(cx.Turn(ask.text, rounds, reply=spec.reply))
                continue
            want = want_of(
                fmt, rows, inner=inner, page=ask.page, file_asked=spec.file_asked,
                says=spec.says, skill=spec.skill, text=text, least_calls=least,
                names={k: s.name for k, s in w.suppliers.items()},
            )  # fmt: skip
            reference = render(want, before=spec.before, after=spec.after)
            expect = cx.Expect("table", want, truth=f"{len(want.rows)} rows", reference=reference)
            turns.append(cx.Turn(ask.text, rounds, expect))
        out.append(
            cx.Case(
                spec.id,
                CATEGORY,
                spec.tier,
                tuple(turns),
                spec.edges,
                skills=((spec.skill, spec.about, text),),
                # a kept result's path is the scripted model's to fill (``KeyedChatModel``)
                keyed=any(_SAVED in str(rnd) for *_, rounds in tables for rnd in rounds),
            )
        )
    return out
