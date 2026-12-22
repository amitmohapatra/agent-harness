"""What stages 7 and 8 share: the skill library (``skills7/``), the data tools from a fixed seed,
the truths the skills' own scripts and rules give, each arm built as a deployment gives it
skills (``docs/skills.md``), one conversation served with ``serve_chat`` and read back as a UI
would (its events, its files, the results routes), and the facts a run's calls show.

How each arm is given its skills (docs/skills.md, "Give them to the agent"):

- react, react-deep: ``ReAct(..., skills=src)``
- middleware: ``create_agent(..., middleware=middleware(skills=src))``
- langgraph (``create_agent`` without the middleware) and graph (built by hand): their tools are
  fixed when built, so ``[*yours, *await h.harness_tools(), *skills.tools(src)]``
- deepagents: ``create_deep_agent(model, **deep_agent(None, skills=src))`` (Deep Agents' own skills
  slot: ``/skills/<name>/SKILL.md`` read with its own ``read_file``)
- openai_agents: ``Agent(tools=[*skills.function_tools(src)])``
- openai-sandbox: ``SandboxAgent(capabilities=[Shell(), skills.openai(src)])``
- claude_agent_sdk: ``ClaudeAgentOptions(plugins=[skills.claude(src)])`` (Claude Code's ``Skill``)
- kimi: ``kimi(skills=src)`` (Kimi Code's own skills folder)
- function: ``@skills.given(src)``: its model has no tools (none by design)
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import random
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import stage1  # noqa: E402
import stage2  # noqa: E402
import stage5  # noqa: E402

HERE: Final = Path(__file__).resolve().parent
LIB: Final = HERE / "skills7"
CORE: Final = LIB / "core"
EMEA: Final = LIB / "emea"
SKILLS: Final = ("regional-sales-review", "inventory-reorder", "customer-churn-brief",
                 "expense-policy-check", "sales-review-emea")  # fmt: skip
MECHANISM: Final = {
    "react": "ReAct(skills=)", "react-deep": "ReAct(skills=) on Deep Agents' files",
    "middleware": "middleware(skills=)", "langgraph": "tools: harness_tools + skills.tools",
    "graph": "tools: harness_tools + skills.tools (built by hand)",
    "deepagents": "deep_agent(skills=): Deep Agents' own slot",
    "openai_agents": "skills.function_tools", "openai-sandbox": "skills.openai (SDK Skills)",
    "claude_agent_sdk": "skills.claude plugin (Claude Code's Skill)",
    "kimi": "kimi(skills=): Kimi Code's skills folder", "function": "skills.given: no tools",
}  # fmt: skip
SYSTEM: Final = "You are the company's operations assistant."
#: tools a file can be written or a command run with, by the names models are offered them
SHELLS: Final = frozenset({"execute", "sandbox_exec", "shell", "exec_command", "Bash", "Shell",
                           "code_interpreter"})  # fmt: skip
OPENERS: Final = frozenset({"Skill", "load_skill", "read_file", "Read", "ReadFile", "ReadMediaFile",
                            "cat", "execute", "sandbox_exec", "Bash", "Shell", "exec_command",
                            "load_skill_file", "view_skill"})  # fmt: skip


# --------------------------------------------------------------------------- data and truths
def _module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    was, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the skill
    try:
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    finally:
        sys.dont_write_bytecode = was
    return module


def stock() -> dict[str, Any]:
    g = random.Random(20261223)
    skus = [{"sku": f"A-{i:02d}", "on_hand": g.randrange(0, 400), "daily_usage": g.randrange(1, 25),
             "lead_time_days": g.randrange(3, 15), "safety_stock": g.randrange(10, 80),
             "pack_size": g.choice([6, 10, 12, 24])} for i in range(1, 31)]  # fmt: skip
    return {"warehouse": "main", "skus": skus}


def expenses() -> dict[str, Any]:
    g = random.Random(20261224)
    rows = []
    for i in range(1, 1501):
        rows.append({"id": f"E-{i:04d}", "employee": f"EMP-{g.randrange(1, 120):03d}",
                     "category": g.choice(["travel", "meals", "software", "hardware", "training"]),
                     "amount": round(g.uniform(5, 900), 2), "date": f"2026-{g.randrange(1, 13):02d}-"
                     f"{g.randrange(1, 29):02d}", "approver_role": g.choice(["team lead", "manager",
                     "director"]), "receipt": g.random() > 0.05, "note": g.choice(["", "client visit",
                     "conference", "team offsite", "renewal"])})  # fmt: skip
    rows[416] |= {"id": "E-0417", "category": "travel", "amount": 740.0, "approver_role": "manager",
                  "receipt": True, "date": "2026-11-03", "note": "client visit"}  # fmt: skip
    return {"currency": "USD", "expenses": rows}


DOCS: Final = stage5.data()
STOCK: Final = stock()
EXPENSES: Final = expenses()
TEXTS: Final = {
    "orders_document": json.dumps(DOCS[0]), "accounts_document": json.dumps(DOCS[1]),
    "stock_levels": json.dumps(STOCK), "expenses_ledger": json.dumps(EXPENSES),
}  # fmt: skip
#: the row counts a UI's table outline of each large result must show
TABLE_ROWS: Final = {"orders_document": len(DOCS[0]["orders"]),
                     "accounts_document": len(DOCS[1]["customers"]),
                     "expenses_ledger": len(EXPENSES["expenses"])}  # fmt: skip


def review() -> dict[str, Any]:
    """What the regional-sales-review script computes (its own code, imported)."""
    script = _module(CORE / "regional-sales-review" / "scripts" / "compute_review.py")
    return script.compute(DOCS[0], DOCS[1])


def reorder() -> tuple[str, list[tuple[str, int]]]:
    script = _module(CORE / "inventory-reorder" / "scripts" / "reorder.py")
    return script.reorder_id(STOCK), script.plan(STOCK)


def churn() -> dict[str, Any]:
    """The churn rule of the reference, and the usual rule (what a model that skipped it gets)."""
    orders, accounts = DOCS
    counted = [o for o in orders["orders"] if o["status"] in ("delivered", "shipped")]
    by: dict[str, list[str]] = {}
    for o in counted:
        by.setdefault(o["customer_id"], []).append(o["date"])
    names = {c["id"]: c for c in accounts["customers"]}
    rule = sorted(names[k]["name"] for k, d in by.items()
                  if names[k]["tier"] in ("gold", "platinum") and len(d) >= 2
                  and max(d) < "2026-10-01")  # fmt: skip
    usual = sorted(names[k]["name"] for k, d in by.items() if max(d) < "2026-10-01")
    assert len(rule) != len(usual)
    return {"count": len(rule), "names": rule, "usual_count": len(usual)}


def kept_path(tool: str) -> str:
    """Where the harness keeps ``tool``'s result for the model (``tools.results``)."""
    from trellis.harness.journal import content_key
    from trellis.harness.tools.results import PREFIX

    return f"{PREFIX}/{content_key('result', TEXTS[tool])}"


def data_tools(*, accounts_fail_once: bool = False) -> list[Any]:
    """The four data tools (deterministic); ``accounts_fail_once``: its first call fails."""
    from trellis import tool

    failed: list[bool] = []

    @tool(side_effects="read")
    def orders_document() -> str:
        """Every order of 2026 as one JSON document: id, customer_id, date, status, channel, line
        items (sku, qty, unit_price), ship_to, payment and notes."""
        return TEXTS["orders_document"]

    @tool(side_effects="read")
    def accounts_document() -> str:
        """Every customer as one JSON document (id, name, tier, account_manager, region, address,
        contacts, industry, since), and each region's quarterly revenue targets (targets)."""
        if accounts_fail_once and not failed:
            failed.append(True)
            raise RuntimeError("the accounts service is temporarily unavailable (503)")
        return TEXTS["accounts_document"]

    @tool(side_effects="read")
    def stock_levels() -> str:
        """The main warehouse's stock levels as JSON: per SKU on_hand, daily_usage,
        lead_time_days, safety_stock and pack_size."""
        return TEXTS["stock_levels"]

    @tool(side_effects="read")
    def expenses_ledger() -> str:
        """Every expense of 2026 as one JSON document: id, employee, category, amount, date,
        approver_role, receipt and note."""
        return TEXTS["expenses_ledger"]

    return [orders_document, accounts_document, stock_levels, expenses_ledger]


def library(*sources: Path, read_only: bool = False, into: Path | None = None) -> Any:
    """The skill source of ``sources`` (each a folder of skill folders); ``read_only``: a copy
    under ``into`` whose files and folders nobody may write (as a deployment's)."""
    import shutil

    from trellis import skills as sk

    if read_only and into is not None:
        copies = []
        for i, src in enumerate(sources):
            dst = into / f"skills-ro-{i}"
            if not dst.exists():
                shutil.copytree(src, dst)
                for p in sorted(dst.rglob("*"), reverse=True):
                    p.chmod(0o555 if p.is_dir() else 0o444)
                dst.chmod(0o555)
            copies.append(dst)
        sources = tuple(copies)
    found = [sk.directory(s) for s in sources]
    return found[0] if len(found) == 1 else sk.combine(*found)


# --------------------------------------------------------------------------- the arms
async def build(name: str, h: Any, tools: list[Any], work: Path, *, skills: Any, plan: list[Any],
                script: list[Any], answer: str, system: str = SYSTEM, box: Any = None,
                claude_sandbox: bool = True) -> tuple[Any, list[Any]]:  # fmt: skip
    """Arm ``name`` given its skills as docs/skills.md says a deployment gives them (MECHANISM);
    the model Haiku (paid) or planned (``plan`` / the fake CLI's ``script``, DRY). ``box``: a
    ``sandbox(...)`` its commands run in, given where its framework takes one (docs/sandbox.md):
    ``ReAct(backend=)``, ``deep_agent(box)``, ``kimi(sandbox=)``, else among its tools (none for
    Claude Code, whose shell is its own: ``claude_sandbox`` turns Claude Code's own sandbox on
    or off)."""
    import dataclasses

    from tests.support import adapters
    from tests.support.arm import native_tools
    from trellis import skills as sk

    stage2.SAID = answer
    if box is not None and name in ("react", "react-deep"):
        from trellis import ReAct

        return ReAct(system_prompt=system, model=adapters.PlannedChat(plan), skills=skills,
                     backend=box), tools  # fmt: skip
    if box is not None and name == "kimi":
        return await stage2.build(name, h, tools, work, answer=answer, system=system, plan=plan,
                                  skills=skills, claude_script=script, sandbox=box)  # fmt: skip
    if box is not None and name not in ("deepagents", "claude_agent_sdk", "openai-sandbox"):
        tools = [*tools, box.tools()]
    if name in ("langgraph", "deepagents", "graph"):
        model = adapters.PlannedChatModel(plan=plan)
        if name == "graph":
            return await adapters._graph(h, tools, work, plan, system=system, skills=skills,
                                         harness_tools=True)  # fmt: skip
        if name == "langgraph":
            from langchain.agents import create_agent

            own = await native_tools(h, *tools, framework="langgraph")
            named = {t.name for t in own}
            given = [*own, *(t for t in await h.harness_tools() if t.name not in named)]
            given += [t for t in (sk.tools(skills) if skills is not None else []) if t.name not in {g.name for g in given}]
            return create_agent(model, tools=given, system_prompt=system), tools
        from deepagents import create_deep_agent

        from trellis import deep_agent

        own = await native_tools(h, *tools, framework="deepagents")
        return create_deep_agent(model=model, tools=own, system_prompt=system,
                                 **deep_agent(box, skills=skills)), tools  # fmt: skip
    target, tools = await stage2.build(name, h, tools, work, answer=answer, system=system,
                                       plan=plan, skills=skills, claude_script=script)  # fmt: skip
    if name == "claude_agent_sdk" and not claude_sandbox:
        target = dataclasses.replace(target, sandbox=None)
    return target, tools


# --------------------------------------------------------------------------- one conversation
class Chat:
    """One arm served with ``serve_chat`` and a file store; turns of one thread; what a UI
    reads back: the events, the files (fetched as the run's user, and as another user), the
    large results' routes. ``restart()``: a new Harness on the same stores."""

    def __init__(self, name: str, work: Path) -> None:
        from trellis.harness.runs import LocalRuns

        self.name, self.work = name, work
        self.files_url = (work / "files").as_uri()
        self.runs = LocalRuns()
        self.thread = f"t-{uuid.uuid4().hex[:8]}"
        self.harnesses: list[Any] = []
        #: what ``build`` is given besides (``box``, ``claude_sandbox``)
        self.given: dict[str, Any] = {}
        #: the harness's settings changed (``host_execution``)
        self.settings: dict[str, Any] = {}
        self.decided: list[str] = []
        self.app: Any = None

    async def start(self, tools: list[Any], *, skills: Any, plan: list[Any], script: list[Any],
                    answer: str, wrap: dict[str, Any] | None = None, target: Any = None,
                    make: Any = None) -> None:  # fmt: skip
        """``make(h)``: an async builder of ``(target, tools)`` on the chat's harness (an arm whose
        sub-agents are wrapped by that harness)."""
        from fastapi import FastAPI

        from tests.support.adapters import options_of
        from trellis import Harness, Hooks, Settings

        decided = self.decided

        class Decided(Hooks):
            async def before_tool(self, call: Any) -> None:
                decided.append(call.tool)

        h = Harness(config=Settings(files_url=self.files_url, **self.settings), runs=self.runs)
        self.harnesses.append(h)
        if make is not None:
            target, tools = await make(h)
        elif target is None:
            target, tools = await build(self.name, h, tools, self.work, skills=skills, plan=plan,
                                        script=script, answer=answer, **(self.given or {}))  # fmt: skip
        agent = h.wrap(target, id=f"haiku-skills-{self.name}", framework_options=options_of(target),
                       hooks=[Decided()], **(wrap or {}))  # fmt: skip
        if tools:
            agent = stage5.armed(agent, tools)
        self.h, self.agent = h, agent
        self.app = FastAPI()
        agent.serve_chat(self.app, identity=lambda request: request.headers.get("x-user", "owner"))

    async def turn(self, text: str, *, answer: str | None = None, zone: str | None = None,
                   at_pause: Any = None, choose: dict[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
        """One user message; the turn as a UI saw it. ``answer``: a question the run ends on is
        answered once with it (the front end's resume); ``choose``: a question that starts with
        one of its keys is answered with the button of that label, each time it is asked (a
        turn left on an open question ends "interrupt"); ``zone``: the user's time zone as their
        app sends it (``forwardedProps.timezone``); ``at_pause``: called before a pause is
        answered (what stands then)."""
        import httpx

        from trellis.harness.agui.sse import decode

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                     base_url="http://agui", timeout=1500) as client:  # fmt: skip
            body: dict[str, Any] = {
                "threadId": self.thread,
                "messages": [{"id": uuid.uuid4().hex[:8], "role": "user", "content": text}]}
            if zone:
                body["forwardedProps"] = {"timezone": zone}
            events = [e for _, e in decode((await client.post("/agui/run", json=body)).text)]
            events, asked = await self._answered(client, events, answer=answer, zone=zone,
                                                 at_pause=at_pause, choose=choose)  # fmt: skip
            self.last_runs = {str(e.get("runId")) for e in events if e.get("runId")}
            return await self._read(client, events, asked)

    async def _answered(self, client: Any, events: list[dict[str, Any]], *, answer: str | None = None,
                        zone: str | None = None, at_pause: Any = None,
                        choose: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
        """The turn whose events so far are ``events``, each pause it ends on answered as a front
        end does (:meth:`turn` says which): its events to the end, and what was asked."""
        from trellis.harness.agui.sse import decode

        asked: list[dict[str, Any]] = []
        for _ in range(8):  # a pause answered as a front end does: a question once, approvals
            last = events[-1] if events else {}
            interrupts = ((last.get("outcome") or {}).get("interrupts") or []) \
                if last.get("type") == "RUN_FINISHED" else []  # fmt: skip
            if not interrupts:
                break
            entry = interrupts[0]
            # the harness says "approval" (an approval is answered yes, as a person who
            # asked for the work would; any other pause is a question)
            question = str(entry.get("reason") or "").lower() != "approval"
            payload: Any = True
            if question:  # the case's own answer first, once; then the button it chooses
                said = str(entry.get("message") or "")
                label = next((x for start, x in (choose or {}).items() if said.startswith(start)), None)
                options = (entry.get("metadata") or {}).get("options") or []
                payload = next((o.get("value") for o in options if label and o.get("label") == label), None)
                if answer is not None and not any(a["question"] and a["answer"] == answer for a in asked):
                    payload = answer
                if payload is None:
                    break  # a question this case does not answer: left open
            asked.append({"reason": entry.get("reason"), "message": str(entry.get("message"))[:300],
                          "question": question, "answer": payload})  # fmt: skip
            if at_pause is not None:
                at_pause()
            resume = {"threadId": self.thread, "messages": [],
                      "resume": [{"interruptId": entry["id"],
                                  "payload": payload}]}  # fmt: skip
            if zone:
                resume["forwardedProps"] = {"timezone": zone}
            events = events + [e for _, e in decode((await client.post("/agui/run", json=resume)).text)]
        return events, asked

    def at_work(self) -> list[str]:
        """What still works for this chat, by the harness's own records: runs not ended (the
        chat's, its sub-agents'), and a Claude Code or Kimi Code session with work in its
        background (a task, or the framework's own turn for one that ended: ``at_work``). Not
        what waits for a person once a question of the chat was left open (nobody answers it)."""
        runs = [r for r in list(self.runs._runs.values()) if not r.status.final]
        waits = lambda r: r.status.value.lower() == "paused"  # noqa: E731
        left_open = any(waits(r) and r.run_id in self.last_runs for r in runs)
        left = [f"{r.agent_id} {r.status.value}" for r in runs if not (left_open and waits(r))]
        left += [f"{type(s).__name__} at work" for s in getattr(self.agent.adapter, "live", ()) if s.at_work()]
        return left

    @contextlib.asynccontextmanager
    async def _thread_stream(self) -> Any:
        """The chat's thread stream (``GET /agui/threads/{id}/events``) as a UI holds it open: a
        queue of ``(run id, event)``, ``None`` once the stream ended. Called as a server calls the
        app: httpx's ASGITransport gives a response only once it is whole, and this one never
        ends."""
        import asyncio
        import codecs

        got: asyncio.Queue[Any] = asyncio.Queue()
        gone = asyncio.Event()
        text, asked = "", False
        utf8 = codecs.getincrementaldecoder("utf-8")()

        async def receive() -> dict[str, Any]:
            nonlocal asked
            if not asked:
                asked = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal text
            if message["type"] == "http.response.start" and message["status"] != 200:
                raise RuntimeError(f"the thread's stream answered HTTP {message['status']}")
            text += utf8.decode(message.get("body") or b"")
            while "\n\n" in text:
                chunk, text = text.split("\n\n", 1)
                lines = chunk.splitlines()
                run = next((x[3:].strip().rpartition(":")[0] for x in lines if x.startswith("id:")), "")
                for x in lines:
                    if x.startswith("data:"):
                        got.put_nowait((run, json.loads(x[5:])))

        path = f"/agui/threads/{self.thread}/events"
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                 "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(),
                 "query_string": b"", "root_path": "", "server": ("agui", 80), "client": ("127.0.0.1", 1),
                 "headers": [(b"host", b"agui"), (b"x-user", b"owner"), (b"accept", b"text/event-stream")]}  # fmt: skip
        serving = asyncio.create_task(self.app(scope, receive, send))
        serving.add_done_callback(lambda _: got.put_nowait(None))
        try:
            yield got, serving
        finally:
            gone.set()
            serving.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await serving

    async def follow(self, want: str, seconds: float = 900.0, quiet: float = 10.0) -> dict[str, Any]:
        """After the last turn, the chat's own turns (a background sub-agent's end told: a run
        the harness starts, ``background.notify``) as a UI holding the thread's stream open gets
        them, each read as a turn is, its pauses answered: until one gave a file whose name ends
        with ``want``, or nothing has worked for the chat (:meth:`at_work`) nor come for
        ``quiet`` seconds (an outcome is told a moment after its run ended), or ``seconds`` have
        passed. ``{"turns", "ended": "file" | "no work left" | "timeout", "at_work", "seconds"}``."""
        import asyncio
        import time

        import httpx

        began = last = time.monotonic()
        coming: dict[str, list[dict[str, Any]]] = {}
        turns: list[dict[str, Any]] = []
        ended = ""
        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://agui",
                              timeout=1500) as client,
            self._thread_stream() as (got, serving),
        ):  # fmt: skip
            while not ended:
                try:
                    entry = await asyncio.wait_for(got.get(), 1)
                except TimeoutError:
                    now = time.monotonic()
                    if self.at_work():
                        last = now
                    ended = "no work left" if now - last > quiet else "timeout" if now - began > seconds else ""
                    continue
                if entry is None:  # it never ends by itself: said, not taken for "no more work"
                    raise RuntimeError(f"the thread's stream ended: {serving.exception() or 'no error'}")
                run, event = entry
                if run in self.last_runs:  # the turns already read, replayed
                    continue
                last = time.monotonic()
                coming.setdefault(run, []).append(event)
                if event.get("type") not in ("RUN_FINISHED", "RUN_ERROR"):
                    continue
                events, asked = await self._answered(client, coming.pop(run))
                self.last_runs |= {run, *(str(e["runId"]) for e in events if e.get("runId"))}
                turns.append(await self._read(client, events, asked))
                if any(str(f["name"]).endswith(want) for f in turns[-1]["files"]):
                    ended = "file"
                elif time.monotonic() - began > seconds:
                    ended = "timeout"
        return {"turns": turns, "ended": ended, "at_work": self.at_work(),
                "seconds": round(time.monotonic() - began, 1)}  # fmt: skip

    async def _read(self, client: Any, events: list[dict[str, Any]], asked: Any) -> dict[str, Any]:
        last = events[-1] if events else {}
        outcome = lib.outcome_of(last)
        calls = stage1.calls_of(events)
        run_id = last.get("runId")
        files = []
        for f in [e["value"] for e in events if e.get("name") == "file"]:
            got = await client.get(f["url"], headers={"x-user": "owner"})
            other = await client.get(f["url"], headers={"x-user": "someone-else"})
            files.append({"name": f.get("file"), "content_type": f.get("content_type"),
                          "source": f.get("source"), "status": got.status_code,
                          "type": got.headers.get("content-type"),
                          "disposition": got.headers.get("content-disposition"),
                          "other_user_status": other.status_code, "bytes": got.content})  # fmt: skip
        ui = []
        for e in events:
            ref = ((e.get("metadata") or {}).get("trellis") or {}).get("result") \
                if e.get("type") == "TOOL_CALL_RESULT" else None  # fmt: skip
            if not ref or not run_id:
                continue
            tool = next((c["tool"] for c in stage1.calls_of(events) if c.get("id") == e.get("toolCallId")),
                        None)  # fmt: skip
            route = f"/agui/runs/{e.get('runId') or run_id}/results/{ref}"
            whole = await client.get(route, params={"limit": "100000000"}, headers={"x-user": "owner"})
            outline = await client.get(f"{route}/tables", headers={"x-user": "owner"})
            tables = outline.json().get("tables", []) if outline.status_code == 200 else []
            first = None
            if tables:
                page = await client.get(f"{route}/tables/{tables[0].get('name')}",
                                        headers={"x-user": "owner"})  # fmt: skip
                first = {"status": page.status_code,
                         "rows": len(page.json().get("rows", [])) if page.status_code == 200 else None,
                         **({} if page.status_code == 200 else {"body": page.text[:600]})}
            text = whole.json().get("text", "") if whole.status_code == 200 else ""
            for c in calls:  # a result kept and cut for the model: its whole text, for the checks
                if c.get("id") == e.get("toolCallId"):
                    c["whole"] = text
            ui.append({"ref": ref, "tool": tool, "route": route, "whole_status": whole.status_code,
                       "whole_body": None if whole.status_code == 200 else whole.text[:600],
                       "tables_body": None if outline.status_code == 200 else outline.text[:600],
                       "whole_bytes": len(text), "tables_status": outline.status_code,
                       "tables": [{"name": t.get("name"), "rows": t.get("rows")} for t in tables],
                       "first_page": first, "matches": next((k for k, v in TEXTS.items() if v == text),
                                                             None)})  # fmt: skip
        return {
            "outcome": outcome,
            "error": None if outcome == "success" else json.dumps(last, default=str)[:600],
            "asked": asked,
            "calls": calls,
            "reply": stage1.reply_of(events),
            "files": files,
            "ui": ui,
            "stream_tools": [e.get("toolCallName") for e in events if e.get("type") == "TOOL_CALL_START"],
            # the run's warnings as the UI gets them (a context fitted, a session compacted)
            "warnings": [e.get("value") for e in events if e.get("type") == "CUSTOM" and e.get("name") == "warning"],
            "first": stage2.first_request(),
        }  # fmt: skip

    async def restart(self, tools: list[Any], **given: Any) -> None:
        await self.start(tools, **given)

    async def close(self) -> None:
        for h in self.harnesses:
            with contextlib.suppress(Exception):
                await h.aclose()


# --------------------------------------------------------------------------- facts of calls
def opened(calls: list[dict[str, Any]]) -> list[str]:
    """The skills whose SKILL.md (or the skill itself) a call opened, in order."""
    out: list[str] = []
    for c in calls:
        tool, args = c["tool"].split("__")[-1], c["args"]
        for s in SKILLS:
            hit = (tool in ("Skill", "load_skill") and s in args and "path" not in args) or \
                f"{s}/SKILL.md" in args  # fmt: skip
            if hit and s not in out:
                out.append(s)
    return out


def read_files(calls: list[dict[str, Any]], skill: str) -> list[str]:
    """The files of ``skill`` a call read (SKILL.md, references, examples, assets, scripts)."""
    names = [p.relative_to(CORE / skill if (CORE / skill).exists() else EMEA / skill).as_posix()
             for p in (CORE / skill if (CORE / skill).exists() else EMEA / skill).rglob("*")
             if p.is_file()]  # fmt: skip
    found = set()
    for c in calls:
        if c["tool"].split("__")[-1] not in OPENERS:
            continue
        for n in names:
            if n in c["args"] or (n == "SKILL.md" and skill in c["args"]
                                  and c["tool"].split("__")[-1] in ("Skill", "load_skill")
                                  and "path" not in c["args"]):  # fmt: skip
                found.add(n)
    return sorted(found)


EXIT: Final = re.compile(r'"exit_code":\s*(-?\d+)|exit code[: ]+(-?\d+)|Exit code (-?\d+)', re.I)


def script_runs(calls: list[dict[str, Any]], script: str) -> list[dict[str, Any]]:
    out = []
    for c in calls:
        if c["tool"].split("__")[-1] in SHELLS and script in c["args"]:
            m = EXIT.search(c["result"])
            code = next((int(g) for g in m.groups() if g is not None), None) if m else None
            out.append({"tool": c["tool"], "command": c["args"][:400], "exit": code,
                        "result": c["result"][:400]})  # fmt: skip
    return out


LARGE: Final = re.compile(r"large_tool_results|tool[-_]?results|tool_output|/tmp/[^\s\"']+\.(?:txt|json)")


def large_tools(calls: list[dict[str, Any]]) -> list[str]:
    """The tools that worked on a large result: the harness's readers, or a tool naming a saved
    result's path (a framework's own reader or shell)."""
    found = set()
    for c in calls:
        tool = c["tool"].split("__")[-1]
        if tool in ("query_result",) or (tool not in TEXTS and LARGE.search(c["args"])):
            found.add(tool)
    return sorted(found)


def token_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]
