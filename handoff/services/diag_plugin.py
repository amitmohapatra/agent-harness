"""Extra output for the ``diag`` suite (``-p diag_plugin``): what the failing live and feature
tests could not say in their own assertions, printed to the job log. Nothing in the harness or
the tests is changed. The plugin wraps test helpers at run time and reads what the services
already keep.

Printed, every line starting ``[diag]``, keys redacted (``report.redact``):

* each tool call as the harness's hooks saw it (``engines.Seen``): asked, with its arguments,
  and ended, with its status;
* each run's result (``engines.Made.run`` / ``resume``): its status, the interrupt's question
  and tool call with arguments, the answer, the error;
* ``proof.recorded``'s two lists: the journal's trajectory and the calls the hooks saw, with
  arguments;
* each read of a thread's transcript (``HistoryAPI``): the roles returned, when they change;
* after each test, every model request the spend meter kept while it ran
  (``SVC_METER_DUMP=1``): the tools offered, the lines that name a skill or the tool hint, and
  the last user text;
* after each test, the memory service's log lines about observations, extraction,
  consolidation and model calls written while it ran;
* on a failure, the locals of each test frame (a settings, harness or client object is never
  printed);
* after the beliefs test (``test_facts_are_consolidated_into_cited_beliefs_once``), the
  beliefs and their source memories, read from the memory database.

It never prints an environment.
"""

from __future__ import annotations

import functools
import json
import os
import pprint
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from report import redact, secrets  # noqa: E402

KNOWN: list[str] = []
HOME = Path(os.environ.get("SVC_HOME") or "/var/tmp/svc")
REQUESTS = HOME / "requests"
MEMORY_LOG = HOME / "stack" / "logs" / "memory.log"
#: memory service log lines worth showing for a run
MEMORY_LINES = re.compile(
    r"memory\.processed|observation|extract|llm\.call|remember|consolidat|belief|reflection|"
    r"memory\.(created|updated|skipped|rejected)|classif|candidate",
    re.I,
)
#: request lines that say what a model was told about skills and tools
TOLD = re.compile(r"skill|Of your tools|load_skill|list_skills|tool_search|SKILL", re.I)
#: object kinds never printed (they hold keys)
SECRET_KINDS = ("Settings", "Harness", "Client", "Admin", "Transport", "Credential", "Key")
_state: dict[str, Any] = {}


def say(*parts: Any) -> None:
    text = " ".join(str(p) for p in parts)
    sys.stdout.write(redact(f"[diag] {text}", KNOWN) + "\n")
    sys.stdout.flush()


def short(value: Any, limit: int = 600) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + f"...(+{len(text) - limit} chars)"


def _secretish(value: Any) -> bool:
    kind = type(value).__name__
    return any(word in kind for word in SECRET_KINDS)


# ----------------------------------------------------------------------------- wrappers
def _call(call: Any) -> str:
    return f"{getattr(call, 'tool', '?')} {short(dict(getattr(call, 'args', {}) or {}), 400)}"


def _result(where: str, result: Any) -> None:
    interrupt = getattr(result, "interrupt", None)
    say(f"{where}: status={getattr(result, 'status', '?')} run={getattr(result, 'run_id', '?')}")
    if interrupt is not None:
        call = getattr(interrupt, "tool_call", None)
        say(f"  interrupt reason={getattr(interrupt, 'reason', '?')} "
            f"question={short(getattr(interrupt, 'question', None), 1200)}")
        say(f"  interrupt tool_call={_call(call) if call is not None else None}")
        say(f"  interrupt options={short(getattr(interrupt, 'options', None), 400)}")
    if getattr(result, "error", None) is not None:
        say(f"  error={short(result.error, 800)}")
    say(f"  answer={short(getattr(result, 'answer', None), 400)}")


def _wrap_engines() -> None:
    try:
        from tests.live import engines
    except ImportError:
        return
    seen, made = engines.Seen, engines.Made
    if getattr(seen, "_diag", False):
        return
    before, after = seen.before_tool, seen.after_tool

    async def before_tool(self: Any, call: Any) -> None:
        say(f"call asked: {_call(call)}")
        await before(self, call)

    async def after_tool(self: Any, call: Any, outcome: Any) -> Any:
        say(f"call ended: {getattr(call, 'tool', '?')} status={getattr(outcome, 'status', '?')} "
            f"output={short(getattr(outcome, 'output', None), 200)}")
        return await after(self, call, outcome)

    seen.before_tool, seen.after_tool, seen._diag = before_tool, after_tool, True
    run, resume = made.run, made.resume

    async def run_(self: Any, question: str, **given: Any) -> Any:
        say(f"run asked: {short(question, 300)} thread={given.get('thread')}")
        result = await run(self, question, **given)
        _result("run", result)
        return result

    async def resume_(self: Any, paused: Any, decision: str, **given: Any) -> Any:
        say(f"resume: decision={decision!r}")
        result = await resume(self, paused, decision, **given)
        _result("resumed", result)
        return result

    made.run, made.resume = run_, resume_


def _wrap_recorded() -> None:
    try:
        from tests.live import proof
    except ImportError:
        return
    original = getattr(proof.recorded, "__wrapped__", proof.recorded)

    @functools.wraps(original)
    def recorded(run: Any, prf: Any, decisions: Any) -> Any:
        say("recorded: trajectory (the journal):")
        for call, outcome in getattr(prf, "trajectory", []):
            say(f"  {_call(call)} -> {getattr(outcome, 'status', '?')}")
        say("recorded: calls (the hooks):")
        for call, outcome in getattr(prf, "calls", []):
            say(f"  {_call(call)} -> {getattr(outcome, 'status', '?')} "
                f"id={getattr(call, 'call_id', getattr(call, 'id', '?'))}")
        say(f"recorded: decisions {short([t for t, _ in decisions], 600)}")
        return original(run, prf, decisions)

    proof.recorded = recorded
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("tests.") and \
                getattr(module, "recorded", None) is original:
            module.recorded = recorded


def _wrap_history() -> None:
    try:
        from trellis.memory.client import HistoryAPI
    except ImportError:
        return
    if getattr(HistoryAPI, "_diag", False):
        return
    read = HistoryAPI.__call__

    async def call(self: Any, **given: Any) -> Any:
        messages = await read(self, **given)
        roles = [str(getattr(m, "role", "?")) for m in messages]
        key = (self._thread(), tuple(roles))
        if _state.get("history") != key:
            _state["history"] = key
            say(f"history of thread {self._thread()}: roles {roles}")
            for m in messages[:6]:
                say(f"  {getattr(m, 'role', '?')}: {short(getattr(m, 'content', ''), 200)}")
        return messages

    HistoryAPI.__call__, HistoryAPI._diag = call, True


# ----------------------------------------------------------------------------- hooks
def pytest_configure(config: pytest.Config) -> None:
    KNOWN[:] = secrets()


def pytest_collection_finish(session: pytest.Session) -> None:
    _wrap_engines()
    _wrap_recorded()
    _wrap_history()
    say(f"selected {len(session.items)} test(s): {[i.nodeid for i in session.items]}")


def pytest_runtest_setup(item: pytest.Item) -> None:
    _state["t0"] = time.time()
    _state["memlog"] = MEMORY_LOG.stat().st_size if MEMORY_LOG.is_file() else 0
    _state.pop("history", None)
    say(f"===== {item.nodeid}")


def pytest_exception_interact(node: Any, call: Any, report: Any) -> None:
    """A failure: the locals of each frame in the tests, in full enough to read."""
    excinfo = call.excinfo
    if excinfo is None:
        return
    say(f"FAILED {node.nodeid} ({report.when}): {short(str(excinfo.value), 1500)}")
    for entry in excinfo.traceback:
        path = str(entry.path)
        if "/tests/" not in path:
            continue
        say(f"--- frame {path.split('/tests/', 1)[1]}:{entry.lineno + 1} {entry.name}")
        for name, value in entry.frame.f_locals.items():
            if name.startswith(("_", "@")) or name in ("h", "harness", "service", "admin", "t", "self") \
                    or _secretish(value) or callable(value) and not hasattr(value, "requests") \
                    or isinstance(value, type) or type(value).__name__ == "module":
                continue
            _local(name, value)


def _local(name: str, value: Any) -> None:
    requests = getattr(value, "requests", None)
    if isinstance(requests, list) and requests:  # a scripted model's prompts (beliefs: M)
        say(f"  {name}.requests: {len(requests)}")
        for n, req in enumerate(requests[-8:], max(len(requests) - 8, 0)):
            for msg in (req.get("messages") or []) if isinstance(req, dict) else []:
                say(f"    [{n}] {msg.get('role')}: {short(str(msg.get('content')), 1500)}")
        return
    text = pprint.pformat(value, width=150, compact=True)
    if text.startswith("<") and " object at 0x" in text and hasattr(value, "__dict__"):
        text = pprint.pformat({k: v for k, v in vars(value).items() if not _secretish(v)},
                              width=150, compact=True)
    say(f"  {name} = {short(text, 3000)}")


def pytest_runtest_teardown(item: pytest.Item) -> None:
    t0 = _state.get("t0", 0)
    _requests(t0)
    _memory_log(_state.get("memlog", 0))
    if "test_facts_are_consolidated_into_cited_beliefs_once" in item.nodeid:
        _beliefs()


def _requests(t0: float) -> None:
    if not REQUESTS.is_dir():
        return
    kept = sorted(p for p in REQUESTS.iterdir() if float(p.name.split("-")[0]) >= t0)
    say(f"model requests during the test: {len(kept)}")
    for n, path in enumerate(kept[:30], 1):
        try:
            body = json.loads(path.read_bytes())
        except ValueError:
            continue
        tools = [t.get("name") for t in body.get("tools") or []]
        system = body.get("system")
        if isinstance(system, list):
            system = "\n".join(b.get("text", "") for b in system if isinstance(b, dict))
        texts = [system or ""]
        last_user = ""
        for m in body.get("messages") or []:
            content = m.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(b.get("text") or b.get("content") or "") for b in content if isinstance(b, dict))
            texts.append(str(content))
            if m.get("role") == "user":
                last_user = str(content)
        say(f"  req {n}: msgs={len(body.get('messages') or [])} tools({len(tools)})="
            f"{short(tools, 900)} tool_choice={body.get('tool_choice')}")
        if not tools:
            say(f"    system: {short(system or '', 200)}")
        told = [line.strip() for t in texts for line in t.splitlines() if TOLD.search(line)]
        for line in list(dict.fromkeys(told))[:14]:
            say(f"    told: {short(line, 400)}")
        say(f"    last user: {short(last_user, 300)}")


def _memory_log(offset: int) -> None:
    if not MEMORY_LOG.is_file():
        return
    with MEMORY_LOG.open("rb") as log:
        log.seek(offset)
        lines = log.read().decode(errors="replace").splitlines()
    picked = [line for line in lines if MEMORY_LINES.search(line)]
    say(f"memory service log during the test: {len(lines)} lines, {len(picked)} about memory work"
        f"{' (last 80 shown)' if len(picked) > 80 else ''}")
    for line in picked[-80:]:
        say(f"  mem| {short(redact(line, KNOWN), 400)}")


def _beliefs() -> None:
    dsn = os.environ.get("FEAT_MEMORY_DSN")
    if not dsn:
        return
    queries = {
        "beliefs": "select b.belief_id, b.scope_key, b.person_key, b.text, b.facet, b.created_at,"
        " b.deleted_at, b.superseded_by, b.proof_count,"
        " (select string_agg(s.memory_id, ',') from belief_sources s"
        "  where s.belief_id = b.belief_id) as source_ids"
        " from beliefs b where b.person_key like '%rita-%' order by b.created_at",
        "the person's Porto memories": "select row_to_json(m)::text from (select memory_id,"
        " memory_type, scope_level, scope_key, visibility, user_id, thread_id, agent_id, content,"
        " observed_at, superseded_by from memories where user_id like 'rita-%'"
        " and content ilike '%porto%' order by observed_at) m",
    }
    for title, sql in queries.items():
        done = subprocess.run(["psql", dsn, "-qAt", "-F", " | ", "-c", sql],
                              capture_output=True, text=True, check=False)
        say(f"{title}:")
        for line in (done.stdout or done.stderr).splitlines()[:40]:
            say(f"  {short(line, 700)}")
