"""Stage 3: Claude Code's agent tools on the real CLI (main and the claude-agent-tools patch).

Records, per run: which of ``SendMessage``, ``ListAgents``, ``TeamCreate``, ``TeamDelete`` (and
``Agent``) the CLI's init message lists; each tool call that reached the harness's decision
point (a ``before_tool`` hook); each call recorded on the run's event stream
(``TOOL_CALL_RESULT``); each pause for a person (the question), approved by this script in the
person's place (at most 3 a run); the outcome and the answer.

    python handoff/haiku/stage3.py --out build/haiku [--runs 2] [--cap 1]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

WATCHED: Final = ("SendMessage", "ListAgents", "TeamCreate", "TeamDelete", "Agent")
PROMPTS: Final = {
    "list-agents": "Use your ListAgents tool to list the agents, then tell me exactly what it "
    "returned.",
    "background-and-message": "Start a background sub-agent (your Agent tool, in the "
    "background) whose task is to write a four-line poem about the sea. Then use your "
    "SendMessage tool to send that sub-agent the message 'make it about mountains instead'. "
    "Then tell me exactly what each tool returned.",
}
#: the fake CLI's turns in the dry mode (no background task: the fake's needs a test to drive it)
DRY: Final = {
    "list-agents": [{"builtin": "ListAgents", "args": {}}, {"text": "{last}"}],
    "background-and-message": [
        {"builtin": "SendMessage", "args": {"to": "poet", "message": "make it about mountains"}},
        {"text": "{last}"},
    ],
}
INIT: dict[str, Any] = {}


def watch_init() -> None:
    from claude_agent_sdk._internal import message_parser

    parse = message_parser.parse_message

    def parsed(data: Any) -> Any:
        if isinstance(data, dict) and data.get("type") == "system" and data.get("subtype") == "init":
            INIT["tools"] = list(data.get("tools") or [])
        return parse(data)

    message_parser.parse_message = parsed  # type: ignore[assignment]


async def one_run(ledger: lib.Ledger, case: str, tmp: Path) -> dict[str, Any]:
    from claude_agent_sdk import ClaudeAgentOptions

    from trellis import Harness, Hooks, Settings
    from trellis.contracts import RunEventType

    INIT.clear()
    decided: list[str] = []

    class Decided(Hooks):
        async def before_tool(self, call: Any) -> None:
            decided.append(call.tool)

    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    row: dict[str, Any] = {"case": case, "adapter": "claude", "variant": "agent-tools"}
    h = Harness(config=Settings(files_url=(work / "files").as_uri()))
    events: list[Any] = []
    asked: list[dict[str, Any]] = []
    try:
        given: dict[str, Any] = {"system_prompt": "You are a helpful assistant.",
                                 "setting_sources": [], "cwd": str(work),
                                 "stderr": lib.cli_stderr}  # fmt: skip
        if lib.dry():
            given["cli_path"] = str(Path("tests/support/fake_claude_cli.py").resolve())
            given["env"] = {
                "FAKE_CLAUDE_SCRIPT": json.dumps(DRY[case]),
                "FAKE_CLAUDE_SESSIONS": str(work),
                "FAKE_CLAUDE_BUILTINS": str(work / "builtins.jsonl"),
            }
        else:
            given["model"] = lib.MODEL
        agent = h.wrap(ClaudeAgentOptions(**given), id=f"haiku-s3-{case}", hooks=[Decided()])
        thread = f"t-{uuid.uuid4().hex[:8]}"
        events += [e async for e in agent.stream(PROMPTS[case], user="owner", thread=thread)]
        for _ in range(3):  # a person's approval, given by the script, at most 3 times
            ends = [e for e in events if e.type is RunEventType.RUN_FINISHED]
            pause = (ends[-1].data or {}).get("interrupt") if ends else None
            if not pause:
                break
            call = pause.get("tool_call") or {}
            asked.append({"tool": call.get("tool") if isinstance(call, dict) else None,
                          "question": str(pause.get("question"))[:300]})  # fmt: skip
            more: list[Any] = []

            async def follow(run_id: str, into: list[Any]) -> None:
                async for event in agent.events(run_id):
                    into.append(event)

            watcher = asyncio.create_task(follow(pause["run_id"], more))
            await asyncio.sleep(0)  # following the run before it goes on
            await agent.resume(pause["interrupt_id"], "approve", reviewer="owner")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(watcher, timeout=120)
            events += more
        finished = [e for e in events if e.type in (RunEventType.RUN_FINISHED, RunEventType.RUN_ERROR)]
        end = finished[-1] if finished else None
        paused = bool(end and end.type is RunEventType.RUN_FINISHED and (end.data or {}).get("interrupt"))
        offered = INIT.get("tools")
        row |= {
            "outcome": ("paused (approvals used up)" if paused else
                        "success" if end and end.type is RunEventType.RUN_FINISHED else
                        f"error: {str(end.data)[:200]}" if end else "no end event"),
            "answer": str(end.data.get("result"))[:500] if end and end.data else None,
            "offered": {n: (n in offered) for n in WATCHED} if offered is not None else None,
            "decided": decided,
            "recorded": [e.data.get("tool") for e in events if e.type is RunEventType.TOOL_CALL_RESULT],
            "asked": asked,
        }  # fmt: skip
    except Exception as exc:  # a run that fails is recorded, never skipped
        row |= {"outcome": "exception", "failure": f"{type(exc).__name__}: {str(exc)[:300]}"}
    finally:
        with contextlib.suppress(Exception):
            await h.aclose()
    row.setdefault("failure", "")
    return ledger.record(mark, **row)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--cap", type=float, default=1.0)
    a = p.parse_args()
    lib.need_key()
    watch_init()
    ledger = lib.Ledger("stage3", a.cap, a.out)
    with tempfile.TemporaryDirectory(prefix="haiku-s3-") as tmp:
        for case in PROMPTS:
            for _ in range(a.runs):
                if ledger.stopped or not ledger.may_start():
                    break
                await one_run(ledger, case, Path(tmp))
    rows = []
    for r in ledger.records:
        offered = r.get("offered")
        rows.append([
            r["case"], r["outcome"][:60],
            ", ".join(n for n, on in offered.items() if on) if offered else "not seen",
            ", ".join(n for n, on in offered.items() if not on) if offered else "not seen",
            ", ".join(t for t in r.get("decided", []) if t in WATCHED) or "-",
            ", ".join(t for t in r.get("recorded", []) if t in WATCHED) or "-",
            "; ".join(f"{q['tool']}: {q['question'][:60]}" for q in r.get("asked", [])) or "-",
            f"{r['usd']:.4f}",
        ])  # fmt: skip
    ledger.report(
        "Stage 3: Claude Code's agent tools (real CLI)" + (" [DRY]" if lib.dry() else ""),
        ["case", "outcome", "offered", "not offered", "decided (hook)", "recorded (event)",
         "asked a person", "usd"],
        rows,
        ["offered: the tool list of the CLI's init message. decided: calls that reached the "
         "harness's before_tool hook. recorded: TOOL_CALL_RESULT events of the run.",
         "Each pause was approved by this script in a person's place; answers and every call "
         "are in stage3.jsonl. TeamCreate/TeamDelete are expected absent from the bundled CLI."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
