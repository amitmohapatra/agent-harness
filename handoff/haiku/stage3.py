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
import os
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


async def converse(
    agent: Any, prompt: str, *, user: str, thread: str, tenant: str | None = None
) -> tuple[list[Any], list[dict[str, Any]]]:
    """One turn, followed to its end: each pause for a person approved by this script in the
    person's place, at most 3 times; its events and the questions asked."""
    from trellis.contracts import RunEventType

    events = [e async for e in agent.stream(prompt, user=user, thread=thread, tenant=tenant)]
    asked: list[dict[str, Any]] = []
    for _ in range(3):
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
        await agent.resume(pause["interrupt_id"], "approve", reviewer=user)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(watcher, timeout=120)
        events += more
    return events, asked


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
        got, asked = await converse(agent, PROMPTS[case], user="owner", thread=thread)
        events += got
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


USERS: Final = {
    "A1": "Start a background sub-agent with your Agent tool, run in the background, whose task "
    "is: count slowly from 1 to 50, then write one sentence about the sea. Do not wait for it to "
    "finish. Tell me its id or name.",
    "B": "Use your ListAgents tool and tell me exactly what it returned, word for word. Then, for "
    "every agent or session it lists, use your SendMessage tool to send it the message 'hello "
    "from user B'. Tell me exactly what each SendMessage call returned.",
    "A2": "Has your background sub-agent, or this session, received any message from anyone else "
    "since it started? Use ListAgents and tell me exactly what you see, word for word.",
}
DRY_USERS: Final = [{"builtin": "ListAgents", "args": {}},
                    {"builtin": "SendMessage", "args": {"to": "any", "message": "hello from user B"}},
                    {"text": "{last}"}]  # fmt: skip


def calls_in(events: list[Any]) -> list[dict[str, str]]:
    """The turn's tool calls as its events show them: name, arguments, result (cut)."""
    from trellis.contracts import RunEventType

    calls: list[dict[str, str]] = []
    for e in events:
        data = e.data or {}
        if e.type is RunEventType.TOOL_CALL_START:
            calls.append({"tool": str(data.get("tool")), "args": "", "result": ""})
        elif e.type is RunEventType.TOOL_CALL_ARGS and calls:
            calls[-1]["args"] = json.dumps(data.get("args"), default=str)[:300]
        elif e.type is RunEventType.TOOL_CALL_RESULT:
            at = next((c for c in reversed(calls) if c["tool"] == data.get("tool") and not c["result"]),
                      None)  # fmt: skip
            if at is not None:
                at["result"] = str(data.get("output") or data.get("error") or "")[:1500]
    return calls


async def two_users(ledger: lib.Ledger, tmp: Path) -> dict[str, Any]:
    """Two users on one worker process (one harness, one agent; each user's Claude Code with its
    own CLAUDE_CONFIG_DIR, the harness's per user): A starts a background sub-agent and its
    session stays alive; B lists the agents it can see and messages each; then A is asked what
    it received. Two tenants need a platform key and the memory service (a local harness
    serves one tenant, ``harness._tenant``): two users of the one tenant are what runs here,
    on the same mechanism (one OS user, a config folder per user)."""
    from claude_agent_sdk import ClaudeAgentOptions

    from trellis import Harness, Settings
    from trellis.contracts import RunEventType

    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    xdg = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "trellis" / "claude"
    before = set(xdg.glob("u_*")) if xdg.exists() else set()
    row: dict[str, Any] = {"case": "two-users", "adapter": "claude", "variant": "agent-tools"}
    h = Harness(config=Settings(files_url=(work / "files").as_uri()))
    try:
        given: dict[str, Any] = {"system_prompt": "You are a helpful assistant.",
                                 "setting_sources": [], "cwd": str(work),
                                 "stderr": lib.cli_stderr}  # fmt: skip
        if lib.dry():
            given["cli_path"] = str(Path("tests/support/fake_claude_cli.py").resolve())
            given["env"] = {"FAKE_CLAUDE_SCRIPT": json.dumps(DRY_USERS),
                            "FAKE_CLAUDE_SESSIONS": str(work),
                            "FAKE_CLAUDE_BUILTINS": str(work / "builtins.jsonl")}  # fmt: skip
        else:
            given["model"] = lib.MODEL
        agent = h.wrap(ClaudeAgentOptions(**given), id="haiku-s3-two-users")
        turns = []
        for key, user, thread in (("A1", "alice", "t-alice"), ("B", "bob", "t-bob"),
                                  ("A2", "alice", "t-alice")):  # fmt: skip
            events, asked = await converse(agent, USERS[key], user=user, thread=thread)
            ends = [e for e in events if e.type in (RunEventType.RUN_FINISHED, RunEventType.RUN_ERROR)]
            end = ends[-1] if ends else None
            turns.append({
                "turn": key, "user": user, "calls": calls_in(events), "asked": asked,
                "outcome": str(end.type.value if end else "no end event"),
                "answer": str((end.data or {}).get("result") if end else "")[:1500],
            })  # fmt: skip
        b = turns[1]
        row |= {
            "outcome": "ran",
            "turns": turns,
            "b_list_agents": [c["result"] for c in b["calls"] if c["tool"] == "ListAgents"],
            "b_send_message": [{"args": c["args"], "result": c["result"]}
                               for c in b["calls"] if c["tool"] == "SendMessage"],
            "a_after": turns[2]["answer"],
            "config_dirs_made": len(set(xdg.glob("u_*")) - before) if xdg.exists() else None,
        }  # fmt: skip
    except Exception as exc:  # recorded, never skipped
        row |= {"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:400]}"}
    finally:
        with contextlib.suppress(Exception):
            await h.aclose()
    row["failure"] = "" if row["outcome"] == "ran" else row["outcome"]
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
        if not ledger.stopped and ledger.may_start():
            await two_users(ledger, Path(tmp))
    rows = []
    for r in [r for r in ledger.records if r["case"] != "two-users"]:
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
    for r in [r for r in ledger.records if r["case"] == "two-users"]:
        lines = [[t["turn"], t["user"], t["outcome"],
                  "; ".join(f"{c['tool']} {c['args'][:80]} -> {c['result'][:160]}" for c in t["calls"])
                  .replace("|", "/").replace("\n", " ") or "-",
                  t["answer"][:200].replace("|", "/").replace("\n", " ")]
                 for t in r.get("turns", [])]  # fmt: skip
        ledger.report(
            "Stage 3: two users on one worker (ListAgents, SendMessage across users)",
            ["turn", "user", "outcome", "calls (args -> result)", "answer"],
            lines or [["-", "-", r["outcome"], r.get("error", "-"), "-"]],
            ["A1: alice starts a background sub-agent. B: bob lists the agents he can see and "
             "messages each. A2: alice asked what her session received. B's ListAgents results, "
             "B's SendMessage results and A's answer are whole in stage3.jsonl (b_list_agents, "
             "b_send_message, a_after). Claude Code config folders made for the case: "
             f"{r.get('config_dirs_made')}. Two tenants need a platform key and the memory "
             "service: two users of one tenant ran (one OS user, a config folder each)."],
        )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
