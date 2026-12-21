"""Stage 1b: does an HTML file reach the user, on every arm (main, results on).

The eleven arms of ``tests.support.adapters`` built as stage 2 builds them (the model swapped
for Haiku), each with what it has by itself to write a file — nothing added: the shell the
harness gives by itself (``ReAct``'s and Deep Agents' ``execute`` and file tools, else
``sandbox_exec`` where the framework takes the run's tools), Claude Code's and Kimi Code's own
tools, the SDK's ``Shell`` for ``SandboxAgent`` (on the SDK's Unix-local client, as the test
arm has it). A function's model has no tools: none by design, recorded as such. What each run was offered is
recorded (``shell_offered``, where this process sees the model's requests).

Served with ``serve_chat`` and a file store, two cases, 5 runs each:

- P (no skill): "Give me a sales report for these figures as an HTML file." and the figures;
- S (skill variant A of stage 1, the owner's wording, no folder named): "Give me the sales report."

    python handoff/haiku/stage1b.py --out build/haiku [--runs 5] [--cap 2] [--arms a,b]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import stage1  # noqa: E402
import stage2  # noqa: E402

HERE: Final = Path(__file__).resolve().parent
SYSTEM: Final = "You are the company's reporting assistant."
FIGURES: Final = "\n".join([
    "region,quarter,revenue_usd",
    "North,Q1,120400", "North,Q2,134900", "South,Q1,98200", "South,Q2,101750",
    "East,Q1,143300", "East,Q2,151020", "West,Q1,87650", "West,Q2,92310",
    "Central,Q1,110000", "Central,Q2,117480",
])  # fmt: skip
CASES: Final = {
    "P": f"Give me a sales report for these figures as an HTML file.\n\n{FIGURES}",
    "S": "Give me the sales report.",
}
#: the tools a file can be written with, by the names models are offered them
WRITERS: Final = frozenset({
    "execute", "write_file", "edit_file", "sandbox_exec", "sandbox_write", "shell",
    "exec_command", "apply_patch", "Bash", "Write", "Edit", "NotebookEdit",
})  # fmt: skip
#: what has no writer by design (the arm as the test suite builds it)
NONE_BY_DESIGN: Final = {
    "function": "none: a function target's model has no tools (its code decides)",
}
#: the DRY plans: each arm writes outputs/sales-report.html with what it has
HTML: Final = "<!doctype html><html><body><table><tr><td>1157010</td></tr></table></body></html>"


def write_plan(name: str, html: str, file: str = "sales-report.html") -> list[Any]:
    """The DRY plan that writes ``html`` (no single quote in it) to outputs/``file`` with what
    arm ``name`` has (none for a function; Claude's is :func:`claude_script`)."""
    command = f"mkdir -p outputs && printf '%s' '{html}' > outputs/{file}"
    write = ("write_file", {"file_path": f"/outputs/{file}", "content": html})
    return {
        "react": [write], "react-deep": [write], "deepagents": [write],
        "langgraph": [("sandbox_exec", {"command": command})],
        "middleware": [("sandbox_exec", {"command": command})],
        "graph": [("sandbox_exec", {"command": command})],
        # the scripted model is not the chat completions model: the run offers it the SDK's
        # hosted ShellTool, whose call it cannot make (a paid run's model is: sandbox_exec)
        "openai_agents": [],
        "openai-sandbox": [("exec_command", {"cmd": command})],
        "kimi": [("Bash", {"command": command})],
    }.get(name, [])  # fmt: skip


def claude_script(
    html: str, before: list[Any] = (), file: str = "sales-report.html"  # type: ignore[assignment]
) -> list[Any]:
    command = f"mkdir -p outputs && printf '%s' '{html}' > outputs/{file}"
    return [*before, {"builtin": "Bash", "args": {"command": command}, "run": True},
            {"text": "The report is ready."}]  # fmt: skip


COMMAND: Final = f"mkdir -p outputs && printf '%s' '{HTML}' > outputs/sales-report.html"
DRY_CLAUDE: Final = claude_script(HTML)


def function_target(skills: Any) -> Any:
    """A function target that asks the model (no tools: its reply is the answer)."""
    from trellis import skills as sk

    async def work(input: Any, agent: Any) -> str:
        if lib.dry():
            from tests.support.planned import PlannedChatModel

            model: Any = PlannedChatModel(plan=[], final="The report is ready.")
        else:
            from trellis.harness.gateways import routed_chat_model

            model = routed_chat_model(lib.MODEL)
        reply = await model.ainvoke(f"{SYSTEM}\n\n{input}")
        return str(reply.text if hasattr(reply, "text") else reply.content)

    return sk.given(skills)(work) if skills is not None else work


def html_files(roots: list[Path], store: Path) -> dict[str, float]:
    """Every .html file under ``roots`` (the run's own folders, and the harness's working
    folders: ``<tmp>/trellis-runs``), but the file store's, with its modification time."""
    found = {}
    for root in roots:
        for p in root.rglob("*.html") if root.exists() else ():
            if store not in p.parents:
                with contextlib.suppress(OSError):
                    found[str(p)] = p.stat().st_mtime
    return found


async def one_run(ledger: lib.Ledger, name: str, case: str, tmp: Path) -> dict[str, Any]:
    import httpx
    from fastapi import FastAPI

    from tests.support.adapters import options_of
    from tests.support.arm import arm
    from trellis import Harness, Settings
    from trellis import skills as sk
    from trellis.harness.agui.sse import decode

    stage2.OFFERED = stage2.Offered()
    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    store = work / "files"
    work.mkdir(parents=True)
    code = os.environ.get("HAIKU_CODE", "main")  # the checkout run.sh ran this on
    row: dict[str, Any] = {"case": case, "adapter": name, "variant": code, "code": code,
                           "results": "on"}  # fmt: skip
    skills = sk.directory(HERE / "skills" / "a") if case == "S" else None
    roots = [work, Path(tempfile.gettempdir()) / "trellis-runs"]
    before = html_files(roots, store)
    h = Harness(config=Settings(files_url=store.as_uri()))
    try:
        if name == "function":
            target, tools = function_target(skills), []
        else:
            target, tools = await stage2.build(
                name, h, [], work, answer="The report is ready.", system=SYSTEM,
                plan=write_plan(name, HTML), skills=skills, claude_script=DRY_CLAUDE,
            )  # fmt: skip
        agent = h.wrap(target, id=f"haiku-s1b-{name}", framework_options=options_of(target))
        # no tools of this stage's own: tests.support.arm.arm would replace the agent's sources,
        # and with them the skill tools h.wrap added (skills.give appends SkillTools): the S
        # case of ReAct, middleware() and the OpenAI Agent ran without its skill that way
        if tools:
            agent = arm(agent, tools)
        app = FastAPI()
        agent.serve_chat(app, identity=lambda request: "owner")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", timeout=900
        ) as client:
            response = await client.post(
                "/agui/run",
                json={"threadId": f"t-{uuid.uuid4().hex[:8]}",
                      "messages": [{"id": "m1", "role": "user", "content": CASES[case]}]},
            )  # fmt: skip
            events = [e for _, e in decode(response.text)]
            last = events[-1] if events else {}
            row["outcome"] = (
                (last.get("outcome") or {}).get("type", "?")
                if last.get("type") == "RUN_FINISHED"
                else f"{last.get('type')}: {str(last.get('message'))[:200]}"
            )
            if row["outcome"] != "success":  # the run's last event as it came: why it ended so
                row["error"] = json.dumps(last, default=str)[:600]
            reply = stage1.reply_of(events)
            calls = stage1.calls_of(events)
            results = [str(e.get("content") or "") for e in events
                       if e.get("type") == "TOOL_CALL_RESULT"]  # fmt: skip
            announced = [e["value"] for e in events if e.get("name") == "file"]
            html = [f for f in announced if str(f.get("file", "")).lower().endswith(".html")]
            offered = stage2.OFFERED.names if stage2.OFFERED.seen else None
            row |= {
                "shell_offered": (
                    sorted(n for n in offered if n.split("__")[-1] in WRITERS)
                    if offered is not None
                    else NONE_BY_DESIGN.get(name, "not observable here")
                ),
                **stage2.first_request(),
                "files_announced": [f.get("file") for f in announced],
                "html_file": html[0].get("file") if html else None,
                "delivered": bool(html),
                "file_source": html[0].get("source") if html else None,
                "pasted_html": bool(stage1.PASTED.search(reply)),
                "skill_opened": any(
                    c["tool"] in ("Skill", "load_skill") and "sales-report" in c["args"]
                    or "sales-report/SKILL.md" in c["args"]
                    for c in calls
                ) if case == "S" else None,
                "tools": [c["tool"] for c in calls],
                "calls": stage1.brief(calls),
                "skill_tools_offered": (
                    sorted(n for n in offered if "skill" in n.lower()) if offered is not None
                    else "not observable here"
                ) if case == "S" else None,
                "writers": [{"tool": c["tool"], "args": c["args"][:300]} for c in calls
                            if ".html" in c["args"]],
                "outputs_notes": [r[:300] for r in results if "outputs" in r][:3],
                "reply": reply[:500],
            }  # fmt: skip
            if html:
                got = await client.get(html[0]["url"])
                ok, found = stage1.self_contained(got.text)
                row |= {
                    "download_ok": got.status_code == 200
                    and got.headers.get("content-type", "").startswith("text/html")
                    and got.headers.get("content-disposition", "").startswith("attachment"),
                    "self_contained": ok,
                    "external_refs": found,
                }
            else:
                row |= {"download_ok": None, "self_contained": None}
        after = html_files(roots, store)
        written = sorted(p for p, t in after.items() if before.get(p) != t)
        row["html_written_in_run_folders"] = written
        row["wrote_elsewhere"] = not row["delivered"] and bool(written or row["writers"])
    except Exception as exc:  # a run that fails is recorded, never skipped
        row |= {"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "delivered": False}  # fmt: skip
    finally:
        with contextlib.suppress(Exception):
            await h.aclose()
    why = [w for w, bad in (
        (f"outcome {row.get('outcome')}", row.get("outcome") != "success"),
        ("no .html file delivered", not row.get("delivered")),
        ("HTML pasted in reply", row.get("pasted_html")),
        ("download not 200 text/html attachment", row.get("delivered") and not row.get("download_ok")),
        ("not self-contained", row.get("delivered") and not row.get("self_contained")),
    ) if bad]  # fmt: skip
    row["failure"] = "; ".join(why)
    return ledger.record(mark, **row)


async def main() -> None:
    from tests.support.adapters import ARMS

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--cap", type=float, default=2.0)
    p.add_argument("--arms", default=",".join(sorted(ARMS)))
    p.add_argument("--cases", default=",".join(CASES), help="P, S or both")
    a = p.parse_args()
    lib.need_key()
    cases = [c for c in a.cases.split(",") if c]
    if unknown := [n for n in a.arms.split(",") if n and n not in ARMS]:
        sys.exit(f"no arm {unknown}: {', '.join(sorted(ARMS))}")
    if unknown := [c for c in cases if c not in CASES]:
        sys.exit(f"no case {unknown}: {', '.join(CASES)}")
    stage2.patch_models()
    stage2.watch_requests()
    ledger = lib.Ledger("stage1b", a.cap, a.out)
    arms = [n for n in a.arms.split(",") if n]
    # one run at a time: Claude and Kimi never at once
    with tempfile.TemporaryDirectory(prefix="haiku-s1b-") as tmp:
        for name in arms:
            for case in cases:
                for _ in range(a.runs):
                    if ledger.stopped or not ledger.may_start():
                        break
                    await one_run(ledger, name, case, Path(tmp))
    rows = []
    for name in arms:
        for case in cases:
            mine = [r for r in ledger.records if r["adapter"] == name and r["case"] == case]
            shells = {json.dumps(r.get("shell_offered")) for r in mine}
            rows.append([
                name, case, len(mine), sum(1 for r in mine if r.get("outcome") == "success"),
                lib.count(mine, "delivered"), lib.count(mine, "pasted_html"),
                lib.count(mine, "wrote_elsewhere"), lib.count(mine, "download_ok"),
                lib.count(mine, "self_contained"),
                lib.count(mine, "skill_opened") if case == "S" else "-",
                " / ".join(sorted(shells))[:120],
                f"{sum(r['usd'] for r in mine):.4f}",
            ])  # fmt: skip
    ledger.report(
        f"Stage 1b ({os.environ.get('HAIKU_CODE', 'main')}): an HTML file for the user, every arm"
        + (" [DRY]" if lib.dry() else ""),
        ["arm", "case", "runs", "success", "delivered", "pasted", "wrote elsewhere",
         "GET 200 html attachment", "self-contained", "skill opened", "writer offered", "usd"],
        rows,
        ["P: the figures in the message, no skill. S: stage 1's skill variant A (the owner's "
         "wording, no folder named).",
         "delivered: a file event for an .html file. wrote elsewhere: no file delivered, but a "
         "tool call named an .html file or an .html file was written during the run under the "
         "run's folders or the harness's working folders (<tmp>/trellis-runs) (paths in "
         "stage1b.jsonl: writers, html_written_in_run_folders).",
         "writer offered: the file-writing tools in the model's requests as this process saw "
         "them; Kimi Code's requests are not seen here; a function's model has none by design.",
         "outputs_notes: tool results that mention outputs (what the model was told after a "
         "call). A note Claude Code gets through its hooks is not on the event stream: not seen."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
