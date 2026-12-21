"""Model-free probe of the UI result routes after a run that called the large documents.

For each arm and each scripted sequence, every TOOL_CALL_RESULT that carries a result ref is
fetched as the stage does (whole, outline, first table page) and printed: URL, status, body cut
to 600 characters, tables, first page's rows, and the truth it was compared with.

    DRY=1 python handoff/haiku/repro/ui_probe.py --out <dir> [--arms react,langgraph,claude_agent_sdk]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib  # noqa: E402
import skillkit as kit  # noqa: E402
import stage1  # noqa: E402
import stage2  # noqa: E402

SHELL = {"react": ("execute", "command"), "langgraph": ("sandbox_exec", "command")}


def sequences(arm: str) -> dict[str, tuple[list[Any], list[Any]]]:
    """name -> (plan for a planned model, script for the fake Claude CLI)."""
    two = [("orders_document", {}), ("accounts_document", {})]
    two_s = [{"tool": "orders_document", "args": {}}, {"tool": "accounts_document", "args": {}}]
    q = ("query_result", {"file_path": kit.kept_path("orders_document"),
                          "sql": "select count(*) from orders"})  # fmt: skip
    out: dict[str, tuple[list[Any], list[Any]]] = {
        "orders only": ([two[0]], [two_s[0]]),
        "orders + accounts": (two, two_s),
        "expenses only": ([("expenses_ledger", {})], [{"tool": "expenses_ledger", "args": {}}]),
        "orders twice": ([two[0], two[0]], [two_s[0], two_s[0]]),
    }
    if arm != "claude_agent_sdk":
        out["orders + accounts + query_result"] = ([*two, q], two_s)
    if arm in SHELL:
        cmd = f"head -c 200 {kit.kept_path('orders_document')}"
        out["orders + accounts + shell read"] = ([*two, (SHELL[arm][0], {SHELL[arm][1]: cmd})], two_s)
    long = "python3 -c \"print('review line ' * 400)\""
    if arm in SHELL:
        out["orders + accounts + a long shell output"] = (
            [*two, (SHELL[arm][0], {SHELL[arm][1]: long})], two_s)
    if arm == "claude_agent_sdk":
        out["orders + accounts + a long Bash output"] = (
            two, [*two_s, {"builtin": "Bash", "args": {"command": long}, "run": True}])
    return out


def check(u: dict[str, Any]) -> tuple[bool, bool]:
    whole = u["whole_status"] == 200 and bool(u["matches"])
    tables = (u["tables_status"] == 200
              and (u["matches"] not in kit.TABLE_ROWS or kit.TABLE_ROWS[u["matches"]] in [t["rows"] for t in u["tables"]])
              and (u["first_page"] or {}).get("status") == 200)  # fmt: skip
    return whole, tables


async def probe(arm: str, name: str, plan: list[Any], script: list[Any], tmp: Path) -> list[str]:
    import httpx

    from trellis.harness.agui.sse import decode

    lines = [f"=== {arm} / {name}"]
    chat = kit.Chat(arm, tmp / f"{arm}-{abs(hash(name))}")
    chat.work.mkdir(parents=True, exist_ok=True)
    try:
        await chat.start(kit.data_tools(), skills=kit.library(kit.CORE), plan=plan, script=[*script, {"text": "done"}],
                         answer="done")  # fmt: skip
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=chat.app), base_url="http://agui",
                                     timeout=600) as client:  # fmt: skip
            body = {"threadId": chat.thread, "messages": [{"id": "m1", "role": "user", "content": "go"}]}
            events = [e for _, e in decode((await client.post("/agui/run", json=body)).text)]
            last = events[-1] if events else {}
            lines.append(f"run: {last.get('type')} {json.dumps(last.get('outcome') or last.get('message'))[:200]}")
            calls = stage1.calls_of(events)
            lines.append("calls: " + ", ".join(c["tool"] for c in calls))
            for e in events:
                if e.get("type") != "TOOL_CALL_RESULT":
                    continue
                tool = next((c["tool"] for c in calls if c.get("id") == e.get("toolCallId")), None)
                ref = ((e.get("metadata") or {}).get("trellis") or {}).get("result")
                lines.append(f"- result of {tool}: event runId={e.get('runId')} ref={ref} content={len(str(e.get('content')))} chars")
            got = await chat._read(client, events, [])
            for u in got["ui"]:
                route = f"/agui/runs/{last.get('runId')}/results/{u['ref']}"
                w, t = check(u)
                lines.append(f"  {u['tool']}: GET {route}?limit=100000000 -> {u['whole_status']} ({u['whole_bytes']} chars); "
                             f"truth: TEXTS[{u['tool']!r}] equal -> matches={u['matches']}")
                lines.append(f"  GET {route}/tables -> {u['tables_status']} tables={u['tables']}; "
                             f"truth rows={kit.TABLE_ROWS.get(u['matches'] or '', '-')}; first page={u['first_page']}")
                if u["whole_status"] != 200 or u["tables_status"] != 200:
                    for path in ("", "/tables"):
                        r = await client.get(route + path, headers={"x-user": "owner"})
                        lines.append(f"    body {path or '(whole)'}: {r.text[:600]}")
                lines.append(f"  -> stage 7 check as run: ui_whole_ok={w} ui_tables_ok={t}")
            import stage7

            v = stage7.verdicts("K1", [got], [])
            lines.append(f"  stage check now: ui_whole_ok={v['ui_whole_ok']} ui_tables_ok={v['ui_tables_ok']} "
                         f"other results={v['ui_other_results']}")
            if not got["ui"]:
                lines.append("  (no result carried a ref)")
    except Exception as exc:
        lines.append(f"EXCEPTION {type(exc).__name__}: {str(exc)[:600]}")
    finally:
        await chat.close()
    return lines


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", default="react,langgraph,claude_agent_sdk")
    a = p.parse_args()
    assert lib.dry(), "model-free only: DRY=1"
    stage2.patch_models()
    a.out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    with tempfile.TemporaryDirectory(prefix="haiku-ui-probe-") as tmp:
        for arm in a.arms.split(","):
            for name, (plan, script) in sequences(arm).items():
                lines += await probe(arm, name, plan, script, Path(tmp))
    (a.out / "ui_probe.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
