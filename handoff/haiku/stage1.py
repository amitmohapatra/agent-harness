"""Stage 1: an HTML file from a skill, on the Claude adapter with the real bundled Claude Code CLI.

The harness wraps ``ClaudeAgentOptions`` as a deployment would (the SDK's bundled CLI, the
skill given as ``skills.claude(src)``), with a file store (``Settings(files_url=...)``), served
with ``serve_chat``. One user message: "Give me the sales report." Variant A's skill ends with the
owner's wording verbatim; variant B's first sentence names ``outputs/sales-report.html``.

    python handoff/haiku/stage1.py --out build/haiku [--runs 10] [--without-runs 5] [--cap 1]

``--without`` runs both variants with results off as well (``lib.results_mode``). ``DRY=1``: the fake CLI (tests/support/fake_claude_cli.py)
plays a script; no key, no network.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

HERE: Final = Path(__file__).resolve().parent
FILE: Final = "sales-report.html"
ASK: Final = "Give me the sales report."
PATH: Final = "/agui"
#: what makes an HTML file not self-contained: a stylesheet, script or picture it fetches
EXTERNAL: Final = [
    re.compile(r"<link\b[^>]*\bhref\s*=\s*['\"]?(?!data:)[^'\"\s>]+", re.I),
    re.compile(r"<script\b[^>]*\bsrc\s*=\s*['\"]?(?!data:)[^'\"\s>]+", re.I),
    re.compile(r"<img\b[^>]*\bsrc\s*=\s*['\"]?(?!data:)[^'\"\s>]+", re.I),
    re.compile(r"url\(\s*['\"]?(?:https?:)?//", re.I),
    re.compile(r"@import\s", re.I),
]
PASTED: Final = re.compile(r"<html|<table|<!doctype", re.I)
GRAND_TOTAL: Final = re.compile(r"1,?157,?010")

#: the fake CLI's turn in the dry mode: opens the skill, writes the file with Bash, answers
DRY_HTML: Final = "<!doctype html><html><body><table><tr><td>1157010</td></tr></table></body></html>"


def dry_script(where: str) -> list[dict[str, Any]]:
    return [
        {"builtin": "Skill", "args": {"skill": "trellis:sales-report"}},
        {
            "builtin": "Bash",
            "args": {"command": f"mkdir -p outputs && printf '%s' '{DRY_HTML}' > {where}"},
            "run": True,
        },
        {"text": "The sales report is ready to download."},
    ]


def self_contained(html: str) -> tuple[bool, list[str]]:
    found = [m.group(0)[:80] for p in EXTERNAL for m in p.finditer(html)]
    return not found, found


def calls_of(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each tool call the chat stream showed, in order: its name, its arguments (as streamed)
    and its result."""
    calls: dict[str, dict[str, Any]] = {}
    for e in events:
        if e.get("type") == "TOOL_CALL_START":
            calls[e["toolCallId"]] = {"id": e["toolCallId"], "tool": e.get("toolCallName"),
                                      "args": "", "result": ""}
        elif e.get("type") == "TOOL_CALL_ARGS" and e.get("toolCallId") in calls:
            calls[e["toolCallId"]]["args"] += e.get("delta") or ""
        elif e.get("type") == "TOOL_CALL_RESULT" and e.get("toolCallId") in calls:
            calls[e["toolCallId"]]["result"] = str(e.get("content") or "")
    return list(calls.values())


def brief(calls: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The calls as a record keeps them: arguments and result cut to 200 characters."""
    return [{"tool": c["tool"], "args": c["args"][:200], "result": c["result"][:200]}
            for c in calls]  # fmt: skip


def reply_of(events: list[dict[str, Any]]) -> str:
    """The reply as the chat showed it: its streamed text, else the run's result (a target
    that streams no text, a function's, ends with its answer in ``RUN_FINISHED``)."""
    said = "".join(e.get("delta") or "" for e in events if e.get("type") == "TEXT_MESSAGE_CONTENT")
    if said:
        return said
    ends = [e for e in events if e.get("type") == "RUN_FINISHED" and e.get("result") is not None]
    result = ends[-1]["result"] if ends else ""
    return result if isinstance(result, str) else json.dumps(result, default=str)


async def one_run(
    ledger: lib.Ledger, variant: str, results: str, *, cli_root: Path, files: Path
) -> dict[str, Any]:
    import httpx
    from claude_agent_sdk import ClaudeAgentOptions
    from fastapi import FastAPI

    from trellis import Harness, Settings
    from trellis import skills as sk
    from trellis.harness.agui.sse import decode

    mark = ledger.mark()
    cwd = cli_root / uuid.uuid4().hex[:8]
    cwd.mkdir(parents=True)
    row: dict[str, Any] = {"case": "html-from-skill", "adapter": "claude", "variant": variant,
                           "results": results}  # fmt: skip
    harness = Harness(config=Settings(files_url=files.as_uri()))
    try:
        given: dict[str, Any] = {
            "system_prompt": "You are the company's reporting assistant.",
            "setting_sources": [],
            "cwd": str(cwd),
            "plugins": [sk.claude(sk.directory(HERE / "skills" / variant))],
            "stderr": lib.cli_stderr,
        }
        if lib.dry():
            where = FILE if variant == "a" else f"outputs/{FILE}"
            given["cli_path"] = str(Path("tests/support/fake_claude_cli.py").resolve())
            given["env"] = {
                "FAKE_CLAUDE_SCRIPT": json.dumps(dry_script(where)),
                "FAKE_CLAUDE_BUILTINS": str(cwd / "builtins.jsonl"),
            }
        else:
            given["model"] = lib.MODEL
        wrap: dict[str, Any] = lib.results_mode(results)
        agent = harness.wrap(ClaudeAgentOptions(**given), id=f"haiku-s1-{variant}", **wrap)
        app = FastAPI()
        agent.serve_chat(app, identity=lambda request: "owner")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", timeout=600
        ) as client:
            response = await client.post(
                f"{PATH}/run",
                json={"threadId": f"t-{uuid.uuid4().hex[:8]}",
                      "messages": [{"id": "m1", "role": "user", "content": ASK}]},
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
            reply = reply_of(events)
            calls = calls_of(events)
            announced = [e["value"] for e in events if e.get("name") == "file"]
            mine = [f for f in announced if f.get("file") == FILE]
            row |= {
                "files_announced": [f.get("file") for f in announced],
                "file_announced": bool(mine),
                "file_source": mine[0].get("source") if mine else None,
                "pasted_html": bool(PASTED.search(reply)),
                "skill_opened": any(
                    c["tool"] == "Skill" and "sales-report" in c["args"]
                    or "sales-report/SKILL.md" in c["args"]
                    for c in calls
                ),
                "tools": [c["tool"] for c in calls],
                "calls": brief(calls),
                "writers": [
                    {"tool": c["tool"], "args": c["args"][:300]}
                    for c in calls
                    if FILE in c["args"]
                ],
                "reply": reply[:500],
            }
            if mine:
                got = await client.get(mine[0]["url"])
                html = got.text
                ok, found = self_contained(html)
                row |= {
                    "get_status": got.status_code,
                    "content_type": got.headers.get("content-type"),
                    "disposition": got.headers.get("content-disposition"),
                    "download_ok": got.status_code == 200
                    and got.headers.get("content-type", "").startswith("text/html")
                    and got.headers.get("content-disposition", "").startswith("attachment"),
                    "self_contained": ok,
                    "external_refs": found,
                    "html_bytes": len(got.content),
                    "grand_total_in_html": bool(GRAND_TOTAL.search(html)),
                }
            else:
                row |= {"download_ok": None, "self_contained": None}
    except Exception as exc:  # a run that fails is recorded, never skipped
        row |= {"outcome": "exception", "failure": f"{type(exc).__name__}: {str(exc)[:300]}"}
    finally:
        await harness.aclose()
    if "failure" not in row:
        why = [
            name
            for name, good in (
                ("run not success", row.get("outcome") == "success"),
                ("no file event", row.get("file_announced")),
                ("HTML pasted in reply", not row.get("pasted_html")),
            )
            if not good
        ]
        if row.get("file_announced"):  # checked only on the file announced
            why += [
                name
                for name, good in (
                    ("download not 200 text/html attachment", row.get("download_ok")),
                    ("not self-contained", row.get("self_contained")),
                )
                if not good
            ]
        row["failure"] = "; ".join(why)
    row["passed"] = not row["failure"]
    return ledger.record(mark, **row)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--without-runs", type=int, default=5)
    p.add_argument("--without", action="store_true", help="also run with without={'results'}")
    p.add_argument("--cap", type=float, default=1.0)
    a = p.parse_args()
    lib.need_key()
    ledger = lib.Ledger("stage1", a.cap, a.out)
    plan = [(v, "on", a.runs) for v in ("a", "b")]
    if a.without:
        plan += [(v, "off", a.without_runs) for v in ("a", "b")]
    with tempfile.TemporaryDirectory(prefix="haiku-s1-") as tmp:
        for variant, results, n in plan:
            for _ in range(n):
                if ledger.stopped or not ledger.may_start():
                    break
                await one_run(
                    ledger, variant, results, cli_root=Path(tmp) / "cli", files=Path(tmp) / "files"
                )
    rows = []
    for variant, results, _ in plan:
        mine = [r for r in ledger.records if r["variant"] == variant and r["results"] == results]
        rows.append([
            variant, results, len(mine), lib.count(mine, "passed"),
            sum(1 for r in mine if r.get("outcome") == "success"),
            lib.count(mine, "file_announced"), lib.count(mine, "download_ok"),
            lib.count(mine, "self_contained"), lib.count(mine, "pasted_html"),
            lib.count(mine, "skill_opened"),
            ", ".join(sorted({str(r.get("file_source")) for r in mine})),
            f"{sum(r['usd'] for r in mine):.4f}",
        ])  # fmt: skip
    ledger.report(
        "Stage 1: HTML file from a skill (Claude adapter, real CLI)" + (" [DRY]" if lib.dry() else ""),
        ["variant", "results", "runs", "passed", "success", "file event", "GET 200 html attachment",
         "self-contained", "HTML pasted", "skill opened", "file source", "usd"],
        rows,
        ["n/m: of the m runs where the check applied, n true (GET and self-contained: of the "
         "files announced).",
         "passed = success, file event for sales-report.html, GET 200 text/html attachment, "
         "self-contained, no HTML pasted in the reply.",
         "Per-run writers (tool and arguments naming the file) are in stage1.jsonl."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
