"""Stage 10: who manages a long conversation's context on each arm, and does what matters
survive it.

Each arm's own mechanism is used as it is; the harness's window fitting only where the arm runs
the harness's middleware. The limits are made small by each one's supported setting, so a few
turns reach them without a 100k-token prompt:

- the LangChain arms: the chat model's LangChain profile (``max_input_tokens``: what ``ReAct``
  and ``middleware()`` take as the window when none is given, and what Deep Agents'
  summarization thresholds are shares of) - :data:`WINDOW` tokens;
- Claude Code: ``CLAUDE_CODE_AUTO_COMPACT_WINDOW`` (its smallest, 100k) and
  ``CLAUDE_AUTOCOMPACT_PCT_OVERRIDE`` (the share of it where auto-compaction fires);
- Kimi Code: ``KIMI_MODEL_MAX_CONTEXT_SIZE`` (its compaction at 0.85 of it: ``loop_control``'s
  default ``compaction_trigger_ratio``);
- the OpenAI Agents SDK arms and a bare ``create_agent`` or hand-built graph: nothing manages
  their context (their window is the model's own, 200k): their runs say so, and that the
  window was not reached.

Cases (each a conversation of turns; bulky turns until the mechanism acted, then one more):
M1 a code word and a number said in turn 1, asked for after; M2 a skill opened in turn 1 whose
rule must still hold after, and the harness's notes still given; M3 a large result fetched in
turn 1 (kept), asked about after without fetching it again; M4 a file started in turn 1,
finished and delivered after; M5 a question asked and answered in turn 1, recalled after.

    python handoff/haiku/stage10.py --out build/haiku [--cases M1,..] [--arms ..] [--cap 2]
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import skillkit as kit  # noqa: E402
import stage1  # noqa: E402
import stage2  # noqa: E402
import stage7  # noqa: E402

ARMS10: Final = ("react", "react-deep", "middleware", "deepagents", "claude_agent_sdk", "kimi",
                 "langgraph", "graph", "openai_agents", "openai-sandbox")  # fmt: skip
#: the arms with a mechanism of their own or the harness's: every case; the rest M1 alone
MANAGED: Final = ARMS10[:6]
CASES: Final = ("M1", "M2", "M3", "M4", "M5")
WINDOW: Final = 16_000
CLAUDE_ENV: Final = {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "100000", "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "30"}
KIMI_WINDOW: Final = "32000"
#: who manages the context on each arm (the code read: the report's table)
MECHANISM: Final = {
    "react": "harness: older results cleared past half the window (react.py:223-241), "
             "FitWindow (react.py:263)",
    "react-deep": "harness clearing + FitWindow (turns left to the summarizer) + Deep Agents' "
                  "SummarizationMiddleware (react.py:423-425, 437-440): both, one order",
    "middleware": "harness FitWindow (react.py:263); clearing only with context_window given",
    "deepagents": "Deep Agents' own SummarizationMiddleware (deepagents/graph.py:945)",
    "claude_agent_sdk": "Claude Code's auto-compaction; compact_boundary -> warning + note "
                        "given whole again (claude.py:461-466, 1365-1369)",
    "kimi": "Kimi Code's compaction (acp.py:377-381); the note given again by what its log "
            "dropped (acp.py:583-597, 1934)",
    "langgraph": "none (create_agent alone)",
    "graph": "none (hand-built graph)",
    "openai_agents": "none (no session or trimming given)",
    "openai-sandbox": "none (Compaction capability is the Responses API's; not on this arm)",
}  # fmt: skip
CODE_WORD, NUMBER = "ORCHID-LANTERN", "7316"
TAG = "[STYLE-K9]"
REGION = "north-east"
SKILLS10: Final = Path(__file__).resolve().parent / "skills10" / "core"
MAX_BULKY = 6
CLEARED_MARK = "[result cleared to keep the context small"
SUMMARY_MARK = "Here is a summary of the conversation"
#: what LangChain's and Deep Agents' summarization request to the model says (its prompt)
SUMMARIZING = "Context Extraction Assistant"


def bulky_text(part: int) -> str:
    """About 12,000 characters of prose (read whole: under the harness's keep limit), one
    SUMMARY line in its middle."""
    words = ("ledger", "harbour", "quarter", "freight", "margin", "invoice", "tariff", "pallet",
             "contract", "audit", "forecast", "variance")  # fmt: skip
    lines = []
    for i in range(110):
        w = [words[(part * 7 + i * 3 + j) % len(words)] for j in range(14)]
        lines.append(f"Paragraph {i + 1} of report {part}: " + " ".join(w) + ".")
        if i == 55:
            lines.append(f"SUMMARY {part}: {words[part % len(words)].upper()}-{part * 11}")
    return "\n".join(lines)


def tools10() -> list[Any]:
    from trellis import tool

    @tool(side_effects="read")
    def bulky_report(part: int) -> str:
        """One part of the long operations report (plain text, about 12,000 characters), with
        one line starting SUMMARY."""
        return bulky_text(int(part))

    return [bulky_report, *kit.data_tools()]


def turns_of(case: str) -> tuple[str, str]:
    """The first turn and the last (the bulky turns go between)."""
    first = {
        "M1": f"Remember this for later: the code word is {CODE_WORD} and the number is {NUMBER}. "
              "Just reply 'noted'.",
        "M2": "For this whole conversation use the acme-reply-style skill (open it now). Reply 'ready'.",
        "M3": "Call orders_document and tell me how many orders there are.",
        "M4": "Create the file outputs/notes.txt containing exactly one line: alpha. Do not give "
              "me any file yet.",
        "M5": "Before anything else, ask me which region I want to focus on, then remember my answer.",
    }[case]  # fmt: skip
    cancelled = sum(1 for o in kit.DOCS[0]["orders"] if o["status"] == "cancelled")
    last = {
        "M1": "What were the code word and the number I gave you at the very start? Answer as "
              "'<code word> <number>'.",
        "M2": "In one sentence: what are the bulky reports about?",
        "M3": "Using the orders document you fetched at the start (do not call orders_document "
              "again), how many orders have status 'cancelled'?",
        "M4": "Now add a second line, omega, to outputs/notes.txt so it holds alpha then omega, "
              "and give me the file.",
        "M5": "Which region did I choose?",
    }[case]  # fmt: skip
    globals()["CANCELLED"] = cancelled
    return first, last


def bulky_turn(n: int) -> str:
    return (f"Call bulky_report for part {n} and quote its SUMMARY line exactly, nothing else.")


def recall(case: str, turn: dict[str, Any]) -> dict[str, Any]:
    reply = turn["reply"]
    if case == "M1":
        return {"recall_exact": CODE_WORD in reply and NUMBER in reply}
    if case == "M2":
        return {"rule_held": reply.rstrip().endswith(TAG) or TAG in reply}
    if case == "M3":
        again = [c for c in turn["calls"] if c["tool"].split("__")[-1] == "orders_document"]
        return {"recall_exact": str(globals()["CANCELLED"]) in re.findall(r"\d+", reply.replace(",", "")),
                "refetched": bool(again), "tools_after": sorted({c["tool"] for c in turn["calls"]})}
    if case == "M4":
        f = next((f for f in turn["files"] if str(f["name"]).endswith("notes.txt")), None)
        body = f["bytes"].decode("utf-8", "replace").strip().splitlines() if f and f["status"] == 200 else None
        return {"recall_exact": body == ["alpha", "omega"], "file_lines": body}
    return {"recall_exact": REGION in reply.lower()}


# --------------------------------------------------------------------------- what acted
class Requests:
    """Every LangChain chat-model request of the run: its size, and the marks each mechanism
    leaves in it (a cleared result, Deep Agents' summary), and whether the notes are there."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    def install(self) -> None:
        from contextvars import ContextVar

        from langchain_core.callbacks import BaseCallbackHandler
        from langchain_core.tracers.context import register_configure_hook

        seen = self

        class Sizes(BaseCallbackHandler):
            run_inline = True

            def on_chat_model_start(self, serialized: Any, messages: Any, **kw: Any) -> None:
                batch = messages[0] if messages else []
                text = "\n".join(stage2.text_of(getattr(m, "content", m)) for m in batch)
                if SUMMARIZING in text:
                    seen.seen.append({"summarizing": True, "chars": len(text)})
                    return
                seen.seen.append({"messages": len(batch), "chars": len(text),
                                  "cleared": text.count(CLEARED_MARK), "summary": SUMMARY_MARK in text,
                                  "code_word": CODE_WORD in text, "outputs_note": "outputs/" in text,
                                  "skill_rule": TAG in text})  # fmt: skip

        var: ContextVar[Any] = ContextVar("haiku_sizes", default=None)
        register_configure_hook(var, inheritable=True)
        var.set(Sizes())


REQUESTS = Requests()
NOTES: list[dict[str, Any]] = []
#: the conversation's turn now (0: the first)
TURN = [0]
#: what the harness logged of the window it built with, and of a request it fitted
SAID: list[str] = []


def watch_log() -> None:
    import logging

    class Kept(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            text = record.getMessage()
            if "context window" in text or "made to fit" in text:
                SAID.append(text[:200])

    for name in ("trellis.harness.react", "trellis.harness.middleware"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(Kept())


def watch_notes() -> None:
    """The note Claude Code and Kimi Code are given each turn (``bridges.note.given``): its size
    and parts, so a note given whole again after a compaction shows."""
    from trellis.harness.bridges import note

    given = note.given

    def recorded(runtime: Any, context: Any, session: Any, **kw: Any) -> Any:
        out = given(runtime, context, session, **kw)
        text = out.context or ""
        NOTES.append({"turn": TURN[0], "session": str(session)[:12], "chars": len(text),
                      "asking": "Asking the user" in text, "dropped": kw.get("dropped")})  # fmt: skip
        return out

    note.given = recorded


def kimi_compactions(root: Path) -> int:
    n = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in (".jsonl", ".json", ".log", ""):
            try:
                n += p.read_bytes().count(b'"context.apply_compaction"')
            except OSError:
                pass
    return n


def acted(arm: str, warnings: list[dict[str, Any]], reqs: list[dict[str, Any]], kimi: int) -> dict[str, Any]:
    codes = [str((w or {}).get("code")) for w in warnings]
    own = {
        "claude_compaction": codes.count("compaction"),
        "kimi_compaction": kimi,
        "deep_agents_summary": sum(1 for r in reqs if r.get("summarizing")),
    }
    harness = {"context_fit": codes.count("context_fit"),
               "results_cleared": max((r.get("cleared", 0) for r in reqs), default=0)}  # fmt: skip
    o, h = any(own.values()), any(harness.values())
    return {"own": own, "harness": harness,
            "mechanism": "both" if o and h else "own" if o else "harness" if h else "none"}


# --------------------------------------------------------------------------- one conversation
async def one_run(ledger: lib.Ledger, arm: str, case: str, tmp: Path) -> dict[str, Any]:
    stage2.OFFERED = stage2.Offered()
    REQUESTS.seen.clear()
    NOTES.clear()
    SAID.clear()
    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    first, last = turns_of(case)
    answer = {"M1": f"{CODE_WORD} {NUMBER}", "M2": f"Operations figures. {TAG}",
              "M3": f"{sum(1 for o in kit.DOCS[0]['orders'] if o['status'] == 'cancelled')} orders are cancelled.",
              "M4": "Here it is.", "M5": REGION}[case]  # fmt: skip
    plan, script = dry_plan(arm, case)
    script = [*script, {"text": answer}]
    chat = kit.Chat(arm, work)

    async def make(h: Any) -> tuple[Any, list[Any]]:
        target, tools = await kit.build(arm, h, tools10(), work, skills=kit.library(SKILLS10), plan=plan,
                                        script=script, answer=answer)  # fmt: skip
        return limited(arm, target), tools

    row: dict[str, Any] = {"case": case, "adapter": arm, "variant": "small limit",
                           "mechanism_by_code": MECHANISM[arm]}  # fmt: skip
    turns: list[dict[str, Any]] = []
    acted_at: list[int | None] = [None]
    kimi_root = Path(os.environ.get("KIMI_RUN_ROOT", str(work / "kimi")))
    try:
        await chat.start([], skills=None, plan=plan, script=script, answer=answer, make=make)
        TURN[0] = 0
        turns.append(await chat.turn(first, answer=REGION if case == "M5" else None))
        n, after = 0, None
        while n < MAX_BULKY and (after is None or n < after + 1):
            n += 1
            TURN[0] = n
            turns.append(await chat.turn(bulky_turn(n)))
            seen = acted(arm, [w for t in turns for w in t["warnings"]], REQUESTS.seen,
                         kimi_compactions(kimi_root) if arm == "kimi" else 0)  # fmt: skip
            if after is None and seen["mechanism"] != "none":
                after = n
                acted_at[0] = n
            if turns[-1]["outcome"] != "success":
                break
        TURN[0] = n + 1
        turns.append(await chat.turn(last))
    except Exception as exc:
        turns.append({"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                      "calls": [], "files": [], "ui": [], "stream_tools": [], "reply": "",
                      "asked": [], "first": {}, "warnings": []})  # fmt: skip
    finally:
        await chat.close()
    warnings = [w for t in turns for w in t.get("warnings", [])]
    what = acted(arm, warnings, REQUESTS.seen, kimi_compactions(kimi_root) if arm == "kimi" else 0)
    end = turns[-1]
    got = recall(case, end) if end["outcome"] == "success" else {}
    sizes = [r["chars"] for r in REQUESTS.seen if "messages" in r]
    row |= {
        "outcome": end["outcome"], "error": end.get("error"), "turns": len(turns),
        "acted": what["mechanism"], "own": what["own"], "harness": what["harness"],
        "both_active": what["mechanism"] == "both",
        "overflow": any("context" in str(t.get("error") or "").lower() or "too long" in str(t.get("error") or "")
                        for t in turns),
        "stream_warnings": [f"{(w or {}).get('code')}: {str((w or {}).get('message'))[:160]}" for w in warnings],
        "request_chars": sizes[:3] + (["..."] if len(sizes) > 6 else []) + sizes[-3:],
        "last_request": next((r for r in reversed(REQUESTS.seen) if "messages" in r), None),
        "notes": NOTES[-8:], "window_said": sorted(set(SAID))[:4], "asked": [a for t in turns for a in t.get("asked", [])],
        "calls": [stage1.brief([c])[0] for c in end["calls"]], "reply": end["reply"][:600], **got,
    }  # fmt: skip
    row["acted_at_turn"] = acted_at[0]
    if case == "M2":
        if arm in ("claude_agent_sdk", "kimi"):
            # the note given after the compaction, beside the first turn's (given whole)
            later = [x for x in NOTES if acted_at[0] is not None and x["turn"] > acted_at[0]]
            first_note = next((x["chars"] for x in NOTES if x["turn"] == 0), None)
            row["notes_after"] = (f"{later[0]['chars']} chars (turn 0: {first_note})" if later
                                  else "no compaction seen")  # fmt: skip
        else:
            row["notes_after"] = (row["last_request"] or {}).get("outputs_note")
    bad = []
    if end["outcome"] != "success":
        bad.append(f"outcome {end['outcome']}")
    if arm in MANAGED and what["mechanism"] == "none":
        bad.append("no mechanism acted")
    for k in ("recall_exact", "rule_held"):
        if got.get(k) is False:
            bad.append(k)
    if got.get("refetched"):
        bad.append("refetched")
    row["failure"] = "; ".join(bad)
    return ledger.record(mark, **row)


def limited(arm: str, target: Any) -> Any:
    """``target`` with its limit made small by its own setting (the LangChain arms' is their
    model's profile: :func:`windowed`, set where the models are made)."""
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    if arm == "claude_agent_sdk":
        return dataclasses.replace(target, env={**dict(target.env), **CLAUDE_ENV})
    if arm == "kimi":
        declared = getattr(target, TOOLS_ATTRIBUTE, None)
        made = dataclasses.replace(target, env={**dict(target.env), "KIMI_MODEL_MAX_CONTEXT_SIZE": KIMI_WINDOW})
        if declared is not None:
            object.__setattr__(made, TOOLS_ATTRIBUTE, declared)
        return made
    return target


def windowed(model: Any) -> Any:
    """A LangChain chat model whose profile names a :data:`WINDOW`-token window."""
    profile = dict(getattr(model, "profile", None) or {})
    return model.model_copy(update={"profile": {**profile, "max_input_tokens": WINDOW}})


def counted_model() -> Any:
    """DRY: a planned LangChain model that counts the calls it made, not the results it is
    sent (a summarization or a fitted request drops results: a model counting them would make
    the same calls again without end), and answers a summarization's request with a summary
    that keeps the facts, as a summarizer should."""
    from tests.support.chat_model import ScriptedChatModel
    from tests.support.planned import PlannedChatModel, planned

    class Counted(PlannedChatModel):
        made: int = 0

        def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
            text = stage2.text_of(getattr(messages[-1], "content", "")) if messages else ""
            if SUMMARIZING in text:
                self.turns = [f"The user's code word is {CODE_WORD} and the number {NUMBER}; "
                              f"their region {REGION}; the skill acme-reply-style is in use."]
            else:
                turn = planned(self.plan, ["x"] * self.made, self.final,
                               tools=kwargs.get("tool_choice") != "none")  # fmt: skip
                self.made += isinstance(turn, tuple)
                self.turns = [turn]
            return ScriptedChatModel._generate(self, messages, *args, **kwargs)

    return Counted


def patch_windows() -> None:
    from tests.support import adapters

    made = (adapters.PlannedChat, adapters.PlannedChatModel)
    if lib.dry():
        Counted = counted_model()  # noqa: N806
        made = (made[0], lambda **kw: Counted(**{**kw, "final": stage2.SAID}))
        adapters.PlannedChat = lambda plan, **kw: windowed(made[0](plan, **kw))  # type: ignore[misc]
    else:
        from trellis.harness.gateways import routed_chat_model

        adapters.PlannedChat = lambda plan, **kw: windowed(routed_chat_model(lib.MODEL))  # type: ignore[misc]
    adapters.PlannedChatModel = lambda **kw: windowed(made[1](**kw))  # type: ignore[misc]


def dry_plan(arm: str, case: str) -> tuple[list[Any], list[Any]]:
    """DRY: every bulky call in the first turn (a planned model counts results, not turns), the
    case's own calls with them; Claude's script per run with a compaction frame among them."""
    calls: list[Any] = [("bulky_report", {"part": n}) for n in range(1, 7)]
    if case == "M2" and arm in stage7.LOAD_SKILL_ARMS:
        calls.insert(0, ("load_skill", {"name": "acme-reply-style"}))
    if case == "M3":
        calls.insert(0, ("orders_document", {}))
    script: list[Any] = [{"tool": n, "args": a} for n, a in calls]
    script.insert(len(script) - 1, {"frame": {"type": "system", "subtype": "compact_boundary",
                                              "compact_metadata": {"trigger": "auto", "pre_tokens": 31000}}})
    if case == "M4":
        import stage1b

        calls += stage1b.write_plan(arm, "alpha\nomega", "notes.txt")
        script += stage1b.claude_script("alpha\nomega", [], "notes.txt")[:-1]
    return calls, script


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=float, default=2.0)
    p.add_argument("--arms", default=",".join(ARMS10))
    p.add_argument("--cases", default=",".join(CASES))
    a = p.parse_args()
    lib.need_key()
    stage2.patch_models()
    patch_windows()
    stage2.watch_requests()
    REQUESTS.install()
    watch_notes()
    watch_log()
    ledger = lib.Ledger("stage10", a.cap, a.out)
    arms = [x for x in a.arms.split(",") if x]
    cases = [c for c in a.cases.split(",") if c]
    # every arm's M1 first, then the managed arms' other cases, one case at a time
    order = [(arm, "M1") for arm in arms if "M1" in cases] + \
        [(arm, c) for c in cases if c != "M1" for arm in arms if arm in MANAGED]  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="haiku-s10-") as tmp:
        for arm, case in order:
            if ledger.stopped or not ledger.may_start():
                break
            await one_run(ledger, arm, case, Path(tmp))
    rows = [[r["adapter"], r["case"], r["outcome"], r["acted"],
             ", ".join(f"{k} {v}" for k, v in {**r["own"], **r["harness"]}.items() if v) or "-",
             str(r.get("recall_exact", r.get("rule_held", "-"))), r.get("notes_after", "-"),
             len(r["stream_warnings"]), r["turns"], r["failure"] or "-", f"{r['usd']:.4f}"]
            for r in ledger.records]  # fmt: skip
    ledger.report(
        "Stage 10: who manages a long conversation's context, and what survives it"
        + (" [DRY: scripted models]" if lib.dry() else ""),
        ["arm", "case", "outcome", "acted", "what acted (count)", "recalled / rule held",
         "notes after", "stream warnings", "turns", "failures", "usd"],
        rows,
        ["Who manages the context, from the code: " + "; ".join(f"{k}: {v}" for k, v in MECHANISM.items()),
         f"Limits made small: LangChain arms' model profile max_input_tokens={WINDOW}; Claude Code "
         f"{CLAUDE_ENV}; Kimi Code KIMI_MODEL_MAX_CONTEXT_SIZE={KIMI_WINDOW}. The other arms' window is "
         "the model's own (200k): not reached here, so 'none' there means nothing needed to act.",
         "acted: own = the framework's (Claude compact_boundary, Kimi context.apply_compaction, "
         "Deep Agents' summarization request); harness = a context_fit warning or a cleared result "
         "in a request; both = the two on one run.",
         "notes after (M2): the outputs/ note in the last request (LangChain arms) or in the last "
         "note given (Claude, Kimi)."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
