"""What a skill's view template (``show``) says of its own data, besides its components:

* ``sources``, by name — ``{"tool": t}`` or ``{"tool": t, "args": {...}}``: the stored result of
  that call of ``t`` in the run and its conversation (a call matches when it was made with
  these arguments, and others; of the same call made again, its newest result); ``{"tool": t,
  "all": true}``: every stored call of ``t`` as one table, its arguments as columns after the
  result's own; ``{"ref": r}``: one stored result;
  ``{"sql": ...}``: the rows of the skill's SQL over the sources named before it, kept as any
  large result is (``results.keep``): a derived result. In SQL a source is the table of its
  name; a binding names it as its ``ref``, which the view is sent with as the stored result's.
* ``when`` on a node: an SQL check; the node is shown only when it returns a row whose first
  value is not false, zero, empty or null.
* ``repeat`` on a node (not the root): an SQL query; the node is shown once a row, in order.
* in a string prop, ``{{ sql: ... }}``: the first value of the query's first row; and in a
  repeated node, ``{{row.x}}``: the value of its row's column ``x`` (in its props, its
  bindings, and in its SQL as a parameter, never as SQL text).

Each SQL is written in the template or names a file of the skill (``queries/<name>.sql``), read
from the version the run loaded. Each runs as ``query_result`` runs the model's
(``query.run``): one read-only SELECT, over the run's own stored results only, in the same
limits. What cannot be filled is :class:`~trellis.harness.views.BadView` naming where; nothing
is left out silently. The harness knows no component: a name is only said."""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final

from trellis.contracts import ToolError
from trellis.harness.runtime import Runtime
from trellis.harness.tools import query, results
from trellis.harness.tools.bound import EMPTY
from trellis.harness.views import BadView

#: Where a skill keeps its SQL files.
QUERIES: Final = "queries/"
#: The keys a source may have.
SOURCE_KEYS: Final = frozenset({"tool", "args", "all", "ref", "sql", "optional"})
#: A tool's result that holds no rows, as a source reads it.
_NONE: Final = frozenset({"", "[]", "{}", "null"})
#: The keys of a node the harness reads and does not send.
OWN_KEYS: Final = ("sources", "when", "repeat")
_FILE: Final = re.compile(r"queries/[\w./-]+\.sql")
_ROW: Final = re.compile(r"\{\{\s*row\.(\w+)\s*\}\}")
_SQL: Final = re.compile(r"\{\{\s*sql:\s*((?:[^{}]|\{\{\s*row\.\w+\s*\}\})+?)\s*\}\}")
_NAME: Final = re.compile(r"[A-Za-z_]\w*")
#: Values a ``when`` check's first value does not hold with, as an answer writes them.
_FALSE: Final = frozenset({"", "false", "0", "0.0"})
#: How an answer says it holds no more (``query._shown_rows``): a line after its rows.
_MORE: Final = "…["


@dataclass
class _Filling:
    """One template being filled: its skill, its sources' texts by name, their stored refs;
    ``newest``: made again after an action, a tool's source takes the newest matching call."""

    runtime: Runtime
    skill: str
    newest: bool = False
    texts: dict[str, str] = field(default_factory=dict)
    refs: dict[str, str] = field(default_factory=dict)
    #: the sources with no rows (:data:`EMPTY`): an optional one not called yet, or a result
    #: of none (``[]``, ``{}``, ``null``)
    empty: set[str] = field(default_factory=set)


async def filled(
    runtime: Runtime, skill: str, view: Any, *, newest: bool = False
) -> tuple[Any, dict[str, str]]:
    """``view``, a template of ``skill``, with its sources found, its nodes kept or repeated
    and its text filled (``None``: its root's ``when`` did not hold), and each source's text
    by its stored ref, for its bindings. ``newest``: made again after an action — a tool's
    source whose calls differ takes the newest (the action's), not an ambiguity to refuse."""
    if not isinstance(view, dict):
        return view, {}
    made = _Filling(runtime, skill, newest=newest)
    await _sources(made, view.get("sources", {}))
    if "repeat" in view:
        raise BadView(f"{_where('repeat', view, '')}: the root of a view is not repeated")
    nodes = await _node(made, view, None, "")
    texts = {made.refs[n]: made.texts[n] for n in made.refs if n not in made.empty}
    return (nodes[0] if nodes else None), {**texts, **({EMPTY: EMPTY} if made.empty else {})}


# --------------------------------------------------------------------------- sources


async def _sources(made: _Filling, given: Any) -> None:
    if not isinstance(given, dict):
        raise BadView("sources: an object of sources by name")
    await query.load(made.runtime)  # its conversation's earlier results, read by reference
    for name, source in given.items():
        _source_checked(name, source)
        try:
            ref, text = await _source(made, source)
            if text is not None and "tool" in source:
                text = _as_source(str(source["tool"]), text)
        except BadView as exc:
            raise BadView(f"source {name}: {exc}") from exc
        if text is None:  # no rows: what reads it reads none
            made.empty.add(name)
            made.refs[name], made.texts[name] = EMPTY, ""
            continue
        if "sql" in source or source.get("all"):  # derived: kept as any large result is
            kept = results.keep(text, tool=name)
            assert kept is not None  # in a run
            ref = results.ref_of(kept)
        made.refs[name], made.texts[name] = ref, text


def _as_source(tool: str, text: str) -> str | None:
    """A tool's result as a source reads it: one that holds no rows none (``[]``, ``{}``,
    ``null``); a list of plain values a table of one column, ``value``; one that is no table
    (no JSON, CSV or rows: a text read as lines) :class:`BadView` naming the tool. What a
    query reads of the result is not this: the model's tables are as they were."""
    if text.strip() in _NONE:
        return None
    if query.rows_of(text)[0] != ["line"]:
        return text
    try:
        held = json.loads(text)
    except ValueError:
        said = f"{tool}'s result is no table (no JSON, CSV or rows): {text[:60]!r}"
        raise BadView(said) from None
    return _of_json(held, text)


def _of_json(held: Any, text: str) -> str | None:
    """A JSON result read as lines (``text``, ``held`` parsed) as a source: none of no rows, a
    list of plain values as a table of one column, ``value``; else as it is."""
    if held in (None, [], {}):
        return None
    if isinstance(held, list) and not any(isinstance(v, dict | list) for v in held):
        return json.dumps([{"value": v} for v in held])
    return text


def _source_checked(name: str, source: Any) -> None:
    """A source's name a SQL name, and it naming a tool, a ref or SQL and nothing else:
    :class:`BadView` saying which it is not."""
    if not _NAME.fullmatch(name) or name == query.TABLE:
        raise BadView(f"source {name}: a source's name is a SQL name, not {query.TABLE}")
    if not isinstance(source, dict) or not SOURCE_KEYS & set(source):
        raise BadView(f"source {name}: names a tool, a ref or sql")
    if unknown := sorted(set(source) - SOURCE_KEYS):
        raise BadView(f"source {name}: unknown key {', '.join(unknown)}")


async def _source(made: _Filling, source: dict[str, Any]) -> tuple[str, str | None]:
    """A source's stored ref (none yet for a derived one) and its text."""
    if "sql" in source:
        return "", await _derived(made, await _sql(made, source["sql"]), {}, ())
    if "ref" in source:
        text = await results.kept_by(made.runtime, str(source["ref"]))
        if text is None:
            raise BadView(f"no stored result {source['ref']}")
        return str(source["ref"]), text
    return await _of_tool(made, source)


async def _of_tool(made: _Filling, source: dict[str, Any]) -> tuple[str, str | None]:
    """A tool's source: the one call of it its ``args`` match, or every one (``all``); an
    ``optional`` one with none yet: none (``None``), its tool being one of the run's."""
    tool, args = str(source.get("tool")), source.get("args")
    if source.get("all") and args is not None:
        raise BadView("args narrows a tool's calls, all takes every one: not both")
    found = _calls(made.runtime, tool)
    if not found and source.get("optional") is True:
        return "", _not_yet(made.runtime, tool)
    if source.get("all"):
        if not found:
            raise BadView(_unmatched(made.runtime, tool, None, found, []))
        return "", await _every(made, found)
    matched = [c for c in found if args is None or _made_with(c[2], args)]
    alike = len({c[0] if c[2] is None else _said(c[2]) for c in matched}) == 1
    if not (alike or (made.newest and matched)):
        raise BadView(_unmatched(made.runtime, tool, args, found, matched))
    return results.ref_of(matched[-1][0]), matched[-1][1]  # the same call made again: its newest


async def source_tools(runtime: Runtime) -> frozenset[str]:
    """The tools a view template of the agent's pinned skills (``<skill>/views/*.json``:
    ``show.TEMPLATES``) names in a source (``{tool}``, with ``args`` or ``all``), at any node:
    their results are what a view reads, kept whatever their size (``results.keep_source``).
    Read once a run; a template that is not JSON names none."""
    if runtime.source_tools is not None:
        return runtime.source_tools
    skills = runtime.agent.skills
    names = await skills.pinned() if skills is not None else ()
    found = [await _named_in(skills, name) for name in names]
    runtime.source_tools = frozenset(t for named in found for t in named)
    return runtime.source_tools


async def _named_in(skills: Any, name: str) -> set[str]:
    """The tools skill ``name``'s view templates name in a source; none of a skill its source
    no longer serves, or of a template that is not JSON."""
    found: set[str] = set()
    try:
        files = (await skills.document(name)).files
        for path in (f for f in files if f.startswith("views/") and f.endswith(".json")):
            found |= _sourced(json.loads(await skills.read_file(name, path)))
    except (ToolError, ValueError, RecursionError):
        return found
    return found


def _sourced(node: Any) -> set[str]:
    """Every tool ``node``'s sources name, its children's too."""
    if isinstance(node, list):
        return {t for n in node for t in _sourced(n)}
    if not isinstance(node, dict):
        return set()
    given = node.get("sources")
    named = {
        s["tool"]
        for s in (given.values() if isinstance(given, dict) else ())
        if isinstance(s, dict) and isinstance(s.get("tool"), str)
    }
    return named | {t for v in node.values() for t in _sourced(v)}


def _not_yet(runtime: Runtime, tool: str) -> None:
    """An optional source's tool, not called yet: one of the run's, else :class:`BadView`."""
    if tool not in runtime.tool_set():
        raise BadView(f"no tool {tool} in this run: an optional source names one of its tools")


def calls(runtime: Runtime) -> list[tuple[str, str, str | None, dict[str, Any] | None]]:
    """Every stored result the run reads (its own, its conversation's earlier turns'), in the
    order it got them: its path, its text, and the call it is the result of — its tool and
    arguments, as kept with it (``Runtime.kept_calls``; an earlier turn's ``ResultRef``; the
    graph's messages, of a result Deep Agents kept itself: ``query.graph_call``),
    else only the tool its table is named by (``Runtime.kept_from``), arguments not known."""
    made = getattr(runtime, "kept_calls", None) or {}
    refs = runtime.replay.journal.result_refs
    named = getattr(runtime, "kept_from", None) or {}
    saved = query.saved(runtime)
    viewed = [p for p in saved if runtime.replay.journal.source_only(p)]  # no table: a view's
    found = []
    for path in [*query.tables(runtime), *viewed]:
        if not path.startswith(f"{results.PREFIX}/"):
            continue  # a file of a graph's own, which no ref names
        if path in made:
            tool, args = made[path]
        elif path in refs:
            tool, args = refs[path].tool, refs[path].args
        else:  # a result its framework kept itself (Deep Agents), else only its table's name
            tool, args = query.graph_call(path) or (named.get(path), None)
        found.append((path, saved[path], tool, args))
    # in the order their calls returned, where known (``Runtime.kept_at``, an earlier turn's
    # ``ResultRef.fetched_at``): the tables' own order puts an earlier turn's kept results
    # before the ones its graph saved, whichever came first
    at = getattr(runtime, "kept_at", None) or {}

    def when(path: str) -> datetime:
        known = at.get(path) or (refs[path].fetched_at if path in refs else None)
        return datetime.min.replace(tzinfo=UTC) if known is None else known

    return sorted(found, key=lambda c: when(c[0]))


def _calls(runtime: Runtime, tool: str) -> list[tuple[str, str, dict[str, Any] | None]]:
    return [(p, t, a) for p, t, name, a in calls(runtime) if name == tool]


def _made_with(args: dict[str, Any] | None, wanted: Any) -> bool:
    """Whether a call ``args`` was made with has each of ``wanted``'s (none known: no)."""
    return (
        args is not None
        and isinstance(wanted, dict)
        and all(k in args and args[k] == v for k, v in wanted.items())
    )


def _unmatched(
    runtime: Runtime,
    tool: str,
    args: Any,
    found: list[tuple[str, str, dict[str, Any] | None]],
    matched: list[tuple[str, str, dict[str, Any] | None]],
) -> str:
    """What a source naming no single call is told: the calls there are to name."""
    if not found:
        tools = sorted({str(c[2]) for c in calls(runtime) if c[2] is not None})
        return f"no stored result of {tool}; stored results come from: {', '.join(tools)}"
    made = "; ".join(_said(c[2]) for c in found)
    if not matched:
        return f"no stored call of {tool} with {_said(args)}; its stored calls: {made}"
    return (
        f"{len(matched)} stored calls of {tool} match ({'; '.join(_said(c[2]) for c in matched)}):"
        " narrow it with args, or take every call with all"
    )


def _said(args: Any) -> str:
    return "arguments not known" if args is None else json.dumps(args, sort_keys=True)


async def _every(made: _Filling, found: list[tuple[str, str, dict[str, Any] | None]]) -> str:
    """Every call of ``found`` as one table, each one's arguments as columns after its rows'
    (a value that is not plain as JSON text), one named as a column of a result is
    ``arg_<name>``: both kept."""
    taken = {c for _, text, _ in found for c in query.columns_of(text)}
    texts, selects, params = {}, [], []
    for n, (_, text, args) in enumerate(found, start=1):
        texts[f"call_{n}"] = text
        select, values = _select(f"call_{n}", args or {}, taken)
        selects.append(select)
        params += values
    return await _derived(made, " UNION ALL BY NAME ".join(selects), texts, params)


def _select(table: str, given: dict[str, Any], taken: set[str]) -> tuple[str, list[Any]]:
    """The SQL reading one call's rows (``table``) with its arguments (``given``) as columns
    after them, and their values."""
    named = "".join(f", ? AS {query._name(_free(k, taken))}" for k in sorted(given))
    return f"SELECT *{named} FROM {table}", [_plain(given[k]) for k in sorted(given)]


def _free(name: str, taken: set[str]) -> str:
    """``name``, or ``arg_`` before it as often as a result's column already has it."""
    while name in taken:
        name = f"arg_{name}"
    return name


def _plain(value: Any) -> Any:
    return value if isinstance(value, str | int | float | bool) else json.dumps(value)


# --------------------------------------------------------------------------- SQL


async def _sql(made: _Filling, given: Any) -> str:
    """The SQL ``given`` says: written in the template, or a file of the skill's loaded
    version it names (``queries/<name>.sql``)."""
    sql = str(given).strip()
    if not _FILE.fullmatch(sql):
        return sql
    skills = made.runtime.agent.skills
    assert skills is not None  # a template is a skill's
    try:
        return (await skills.read_file(made.skill, sql)).strip()
    except ToolError as exc:
        raise BadView(exc.message) from exc


async def _answer(made: _Filling, sql: str, params: Any = ()) -> list[list[str]]:
    """``sql``'s rows (its first :data:`~trellis.harness.tools.query.ROWS`), its header first,
    each value as an answer writes it, run as ``query_result`` runs the model's — no rows, no
    header, where it reads a source with no rows (:func:`_over_empty`)."""
    _limited(sql)
    if _over_empty(made, sql):
        return [[]]
    found = _ran(await query.run(None, sql, params, past=made.texts))
    lines = list(csv.reader(io.StringIO(found)))
    if lines and lines[-1] and lines[-1][0].startswith(_MORE):
        raise BadView(f"more than {query.ROWS} rows: aggregate, or LIMIT them")
    return lines


def _over_empty(made: _Filling, sql: str) -> bool:
    """Whether ``sql`` reads a source with no rows (:attr:`_Filling.empty`): a table it reads,
    as DuckDB parses it — not a column or a text of the same name."""
    if not made.empty:
        return False
    with query.ENGINE.opened() as db:
        read = {t.lower() for t in query.ENGINE.asked(db, sql)}
    return bool(read & {n.lower() for n in made.empty})


def _ran(found: Any) -> Any:
    """What ``query.run`` answered, or :class:`BadView` in its words where it says what is
    wrong (its answer starts ``Error:``)."""
    if isinstance(found, str) and found.startswith("Error"):
        raise BadView(found.removeprefix("Error: "))
    return found


async def _derived(made: _Filling, sql: str, texts: dict[str, str], params: Any) -> str:
    """Every row of ``sql``, over the sources so far and ``texts``, as a result the readers
    read back as its table (``query.every_row``), checked as the model's SQL is."""
    _limited(sql)
    past = {**made.texts, **texts}
    shown = _ran(await query.run(None, sql, params, past=past))
    return str(_ran(await query.every_row(shown, None, sql, params, past=past)))


def _limited(sql: str) -> None:
    if len(sql) > query.SQL_CHARS:
        raise BadView(f"the query is longer than {query.SQL_CHARS} characters")


def _rowed(sql: str, row: Mapping[str, str] | None) -> tuple[str, list[str]]:
    """``sql`` with each ``{{row.x}}`` a parameter, and their values."""
    params: list[str] = []

    def value(match: re.Match[str]) -> str:
        params.append(_value(match, row))
        return "?"

    return _ROW.sub(value, sql), params


def _value(match: re.Match[str], row: Mapping[str, str] | None) -> str:
    name = match.group(1)
    if row is None:
        raise BadView(f"{{{{row.{name}}}}} is filled only in a repeated node")
    if name not in row:
        raise BadView(f"no column {name} in the row ({', '.join(row)})")
    return row[name]


# --------------------------------------------------------------------------- nodes


def _where(what: str, node: dict[str, Any], at: str) -> str:
    return f"{what} of {node.get('component')} at {at or '/'}"


async def _node(
    made: _Filling, node: Any, row: Mapping[str, str] | None, at: str
) -> list[dict[str, Any]]:
    """``node`` as it is shown: none (its ``when`` did not hold), once a row of its
    ``repeat``, or once; its text filled, its bindings naming stored refs."""
    if not isinstance(node, dict):
        return [node]  # a view's check refuses it (``show.checked``)
    if "repeat" in node:  # never the root's (:func:`filled`)
        rows = await _rows(made, node, row, at)
        once = {k: v for k, v in node.items() if k != "repeat"}
        return [shown for r in rows for shown in await _node(made, once, r, at)]
    if "when" in node and not await _holds(made, node, row, at):
        return []
    shown = {k: v for k, v in node.items() if k not in OWN_KEYS}
    try:
        await _filled_text(made, shown, row)
    except BadView as exc:
        raise BadView(f"{_where('text', node, at)}: {exc}") from exc
    if isinstance(shown.get("children"), list):
        shown["children"] = await _children(made, shown["children"], row, at)
    return [shown]


async def _filled_text(
    made: _Filling, shown: dict[str, Any], row: Mapping[str, str] | None
) -> None:
    """A node's props with their text filled, its bindings naming stored refs."""
    if "props" in shown:
        shown["props"] = await _text(made, shown["props"], row)
    if isinstance(shown.get("bind"), dict):
        shown["bind"] = {p: _bound(made, b, row) for p, b in shown["bind"].items()}


async def _children(
    made: _Filling, children: list[Any], row: Mapping[str, str] | None, at: str
) -> list[dict[str, Any]]:
    """A node's children as they are shown (:func:`_node`, each where it is)."""
    return [
        n for i, c in enumerate(children) for n in await _node(made, c, row, f"{at}/children/{i}")
    ]


async def _rows(
    made: _Filling, node: dict[str, Any], row: Mapping[str, str] | None, at: str
) -> list[dict[str, str]]:
    try:
        sql, params = _rowed(await _sql(made, node["repeat"]), row)
        head, *rows = await _answer(made, sql, params)
    except BadView as exc:
        raise BadView(f"{_where('repeat', node, at)}: {exc}") from exc
    return [dict(zip(head, r, strict=True)) for r in rows]


async def _holds(
    made: _Filling, node: dict[str, Any], row: Mapping[str, str] | None, at: str
) -> bool:
    try:
        sql, params = _rowed(await _sql(made, node["when"]), row)
        _, *rows = await _answer(made, sql, params)
    except BadView as exc:
        raise BadView(f"{_where('when', node, at)}: {exc}") from exc
    return bool(rows and rows[0] and rows[0][0].lower() not in _FALSE)


async def _text(made: _Filling, value: Any, row: Mapping[str, str] | None) -> Any:
    """``value`` (a prop) with each string's ``{{ sql: ... }}`` and ``{{row.x}}`` filled."""
    if isinstance(value, dict):
        return {k: await _text(made, v, row) for k, v in value.items()}
    if isinstance(value, list):
        return [await _text(made, v, row) for v in value]
    if not isinstance(value, str):
        return value
    parts, end = [], 0
    for match in _SQL.finditer(value):
        sql, params = _rowed(await _sql(made, match.group(1)), row)
        if _over_empty(made, sql):  # a source with no rows: null, or nothing in a longer text
            if match.span() == (0, len(value)):
                return None
            parts.append(_ROW.sub(lambda m: _value(m, row), value[end : match.start()]))
            end = match.end()
            continue
        _, *rows = await _answer(made, sql, params)
        if not rows or not rows[0]:
            raise BadView("the query returned no row")
        parts += [_ROW.sub(lambda m: _value(m, row), value[end : match.start()]), rows[0][0]]
        end = match.end()
    return "".join([*parts, _ROW.sub(lambda m: _value(m, row), value[end:])])


def _bound(made: _Filling, binding: Any, row: Mapping[str, str] | None) -> Any:
    """A binding naming a source by its ref, as the source's stored ref, its ``{{row.x}}``
    filled."""
    filled = _rowed_values(binding, row)
    if isinstance(filled, dict) and filled.get("ref") in made.refs:
        filled["ref"] = made.refs[filled["ref"]]
    return filled  # anything else a view's check refuses (``bound.bindings``)


def _rowed_values(value: Any, row: Mapping[str, str] | None) -> Any:
    """``value`` with each string's ``{{row.x}}`` filled."""
    if isinstance(value, dict):
        return {k: _rowed_values(v, row) for k, v in value.items()}
    if isinstance(value, list):
        return [_rowed_values(v, row) for v in value]
    return _ROW.sub(lambda m: _value(m, row), value) if isinstance(value, str) else value
