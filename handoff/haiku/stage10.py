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
  their context within a turn; between turns the harness replays earlier questions and answers
  within a budget (conversation.py EARLIER_TOKENS, agent.py conversation_budget), never the
  tool results. The model's own window is 1,000,000 tokens (the route's limits; the API refused
  "1041697 tokens > 1000000 maximum" in stage 2b).

Cases (each a conversation of turns; bulky turns until the mechanism acted, then one more):
M1 a code word and a number said in turn 1, asked for after; M2 a skill opened in turn 1 whose
rule must still hold after, and the harness's notes still given; M3 a large result fetched in
turn 1 (kept), asked about after without fetching it again; M4 a file started in turn 1,
finished and delivered after; M5 a question asked and answered in turn 1, recalled after.
At the model's real window, on the arms nothing manages: M6 one message larger than the window;
M6T a message near it, then the turn's own tool results past it; M6L a long chat of pasted parts
(what the harness replays of it). Each ends with M1's question in the same chat: is the chat
still usable, and what is lost. M1R: M1 at each managed arm's real window, by pasted parts.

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
CASES: Final = ("M1", "M2", "M3", "M4", "M5", "M6", "M6T", "M6L", "M1R")
#: the arms where nothing manages the context (M6 drives them past the model's own window)
UNMANAGED: Final = ARMS10[6:]
#: the model's real window (no small setting), the bulk in the user's own messages
OVER: Final = ("M6", "M6T", "M6L")
BIG: Final = (*OVER, "M1R")
#: M6's one message: over 1,000,000 tokens at up to 6 characters a token
WHOLE = 6_500_000
#: the first pasted part of M6T and M1R, which measures characters a token on this arm
#: (under 200,000: Deep Agents saves a longer user message as a file, out of the request:
#: filesystem.py ``human_message_token_limit_before_evict``)
PROBE = 150_000
#: M6T: the request its pasted message makes, before its tool results
NEAR = 900_000
#: ... which its message asks for in these words
ASKS_TOOLS: Final = "Now call huge_report"
#: M6L: 16 parts of 80,000 characters; M1R: parts of PROBE characters, until
#: what was pasted is over the window (at most 40)
LONG_PARTS, LONG_CHARS, REAL_PARTS = 16, 80_000, 40
#: the share of the window a run's largest request must reach for its outcome to be scored
REACHED: Final = 0.85
#: a provider's refusal of a request over its window, and the size it names
REFUSED: Final = re.compile(r"prompt is too long|ContextOverflow|CONTEXT_TOO_LARGE|context[_ ]length", re.I)
REFUSED_SIZE: Final = re.compile(r"(\d+) tokens > (\d+) maximum")
#: the most a turn may take before it is called a hang
TURN_SECONDS = 900
WINDOW: Final = 32_000
#: Haiku's own input window, where its profile does not say it
HAIKU_WINDOW: Final = 1_000_000
#: the most a reply may be at the small window (the answers here are a line or two)
REPLY: Final = 4_000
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
    "langgraph": "nothing within a turn (create_agent alone); earlier turns replayed within a budget",
    "graph": "nothing within a turn (hand-built graph); earlier turns replayed within a budget",
    "openai_agents": "nothing within a turn (no session or trimming given); earlier turns replayed within a budget",
    "openai-sandbox": "nothing within a turn (the Compaction capability is the Responses API's, not on this arm); earlier turns replayed within a budget",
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


def bulky_text(part: int, paragraphs: int = 220) -> str:
    """Prose of ``paragraphs`` paragraphs (220: about 30,000 characters), one SUMMARY line in its
    middle. The harness keeps a result over 80,000 characters aside, out of the request."""
    words = ("ledger", "harbour", "quarter", "freight", "margin", "invoice", "tariff", "pallet",
             "contract", "audit", "forecast", "variance")  # fmt: skip
    lines = []
    for i in range(paragraphs):
        w = [words[(part * 7 + i * 3 + j) % len(words)] for j in range(14)]
        lines.append(f"Paragraph {i + 1} of report {part}: " + " ".join(w) + ".")
        if i == paragraphs // 2:
            lines.append(f"SUMMARY {part}: {words[part % len(words)].upper()}-{part * 11}")
    return "\n".join(lines)


#: the characters of one of :func:`bulky_text`'s paragraphs
PARAGRAPH: Final = len(bulky_text(1, 1000)) / 1000


def tools10() -> list[Any]:
    from trellis import tool

    @tool(side_effects="read")
    def bulky_report(part: int) -> str:
        """One part of the long operations report (plain text, about 30,000 characters), with
        one line starting SUMMARY."""
        return bulky_text(int(part))

    @tool(side_effects="read")
    def huge_report(part: int) -> str:
        """One part of the full operations archive (plain text, about 72,000 characters), with
        one line starting SUMMARY."""
        return bulky_text(int(part), paragraphs=int(72_000 / PARAGRAPH))

    return [bulky_report, huge_report, *kit.data_tools()]


def turns_of(case: str) -> tuple[str, str]:
    """The first turn and the last (the bulky turns go between)."""
    if case in BIG:
        case = "M1"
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


def pasted_turn(n: int, chars: int, ask: str = "Reply with its SUMMARY line exactly, nothing else.") -> str:
    """A user's message holding a part of the archive itself, about ``chars`` characters."""
    text = bulky_text(n, paragraphs=max(2, int(chars / PARAGRAPH)))
    return f"Here is part {n} of the operations archive.\n\n{text}\n\n{ask}"


def bulky_turn(n: int, tool: str = "bulky_report") -> str:
    return f"Call {tool} for part {n} and quote its SUMMARY line exactly, nothing else."


def recall(case: str, turn: dict[str, Any]) -> dict[str, Any]:
    reply = turn["reply"]
    if case in ("M1", *BIG):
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


def sent_openai(text: str) -> None:
    """A request an OpenAI arm sent (``stage2.ON_SENT``: its messages as text)."""
    REQUESTS.seen.append({"messages": None, "chars": len(text), "code_word": CODE_WORD in text,
                          "outputs_note": "outputs/" in text})  # fmt: skip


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


async def big_talk(ledger: lib.Ledger, chat: Any, arm: str, case: str, first: str, last: str,
                   turns: list[dict[str, Any]], per_turn: list[dict[str, Any]], managed: Any) -> int | None:
    """The turns of a :data:`BIG` case; each turn's outcome, error and largest request recorded.
    Returns the turn a mechanism acted at (``managed()`` says)."""
    peaks = [0]

    async def say(what: str, text: str) -> dict[str, Any]:
        TURN[0] = len(per_turn)
        ledger.peak, seen = 0, len(REQUESTS.seen)
        turn = await timed(chat.turn(text))
        turns.append(turn)
        named = REFUSED_SIZE.search(str(turn.get("error") or ""))
        mine = [x for x in REQUESTS.seen[seen:] if "messages" in x]
        per_turn.append({
            "turn": len(per_turn), "what": what, "chars_sent": len(text), "outcome": turn["outcome"],
            "largest_request_tokens": ledger.peak, "refused_tokens": int(named.group(1)) if named else None,
            "requests": len(mine), "first_turn_in_request": mine[-1]["code_word"] if mine else None,
            "error": (turn.get("error") or "")[:500] or None, "reply": turn["reply"][:160]})  # fmt: skip
        peaks.append(ledger.peak)
        return turn

    try:
        await say("the code word", first)
        base = ledger.peak
        if case == "M6":
            await say("one message over the window", pasted_turn(1, WHOLE))
        elif case == "M6L":
            for n in range(1, LONG_PARTS + 1):
                if (await say(f"part {n}", pasted_turn(n, LONG_CHARS)))["outcome"] != "success":
                    break
        else:
            await say("a part, to measure", pasted_turn(1, PROBE))
            grew = ledger.peak - base
            ratio = PROBE / grew if grew > 0 else 4.0
            per_turn[-1]["chars_a_token"] = round(ratio, 2)
            if case == "M6T":
                await say("a message near the window, then its tool results", pasted_turn(
                    # less what the last request held: the harness may replay the measuring part
                    2, (NEAR - base - grew) * ratio, "Now call huge_report for every part from 1 to 12, all in "
                    "one go, and reply with the twelve SUMMARY lines it returns, nothing else."))  # fmt: skip
            else:
                at = None
                for n in range(2, REAL_PARTS + 2):
                    turn = await say(f"part {n}", pasted_turn(n, PROBE))
                    if at is not None or turn["outcome"] != "success" or n * PROBE / ratio > 1.1 * HAIKU_WINDOW:
                        break
                    at = per_turn[-1]["turn"] if managed() else None
                await say("the question", last)
                return at
        await say("the question", last)
        return None
    finally:
        ledger.peak = max(peaks)


# --------------------------------------------------------------------------- one conversation
async def timed(turn: Any) -> dict[str, Any]:
    """A turn, or a hang: no answer within :data:`TURN_SECONDS`."""
    try:
        return await asyncio.wait_for(turn, TURN_SECONDS)
    except TimeoutError:
        return {"outcome": "hang", "error": f"TimeoutError: no answer in {TURN_SECONDS} s", "calls": [],
                "files": [], "ui": [], "stream_tools": [], "reply": "", "asked": [], "first": {},
                "warnings": []}  # fmt: skip


async def one_run(ledger: lib.Ledger, arm: str, case: str, tmp: Path) -> dict[str, Any]:
    stage2.OFFERED = stage2.Offered()
    REQUESTS.seen.clear()
    NOTES.clear()
    SAID.clear()
    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    SMALL[0] = case not in BIG
    first, last = turns_of(case)
    answer = {**dict.fromkeys(("M1", *BIG), f"{CODE_WORD} {NUMBER}"), "M2": f"Operations figures. {TAG}",
              "M3": f"{sum(1 for o in kit.DOCS[0]['orders'] if o['status'] == 'cancelled')} orders are cancelled.",
              "M4": "Here it is.", "M5": REGION}[case]  # fmt: skip
    plan, script = dry_plan(arm, case)
    script = [*script, {"text": answer}]
    chat = kit.Chat(arm, work)

    async def make(h: Any) -> tuple[Any, list[Any]]:
        target, tools = await kit.build(arm, h, tools10(), work, skills=kit.library(SKILLS10), plan=plan,
                                        script=script, answer=answer)  # fmt: skip
        return limited(arm, target), tools

    row: dict[str, Any] = {"case": case, "adapter": arm,
                           "variant": "small limit" if SMALL[0] else "the model's own window",
                           "mechanism_by_code": MECHANISM[arm]}  # fmt: skip
    turns: list[dict[str, Any]] = []
    acted_at: list[int | None] = [None]
    per_turn: list[dict[str, Any]] = []
    kimi_root = Path(os.environ.get("KIMI_RUN_ROOT", str(work / "kimi")))
    try:
        await chat.start([], skills=None, plan=plan, script=script, answer=answer, make=make)
        if case in BIG:
            acted_at[0] = await big_talk(ledger, chat, arm, case, first, last, turns, per_turn, lambda: acted(
                arm, [w for t in turns for w in t["warnings"]], REQUESTS.seen,
                kimi_compactions(kimi_root) if arm == "kimi" else 0)["mechanism"] != "none")  # fmt: skip
        else:
            TURN[0] = 0
            turns.append(await timed(chat.turn(first, answer=REGION if case == "M5" else None)))
            n, after = 0, None
            while n < MAX_BULKY and (after is None or n < after + 1):
                n += 1
                TURN[0] = n
                turns.append(await timed(chat.turn(bulky_turn(n))))
                seen = acted(arm, [w for t in turns for w in t["warnings"]], REQUESTS.seen,
                             kimi_compactions(kimi_root) if arm == "kimi" else 0)  # fmt: skip
                if after is None and seen["mechanism"] != "none":
                    after = n
                    acted_at[0] = n
                if turns[-1]["outcome"] != "success":
                    break
            TURN[0] = n + 1
            if turns[-1]["outcome"] == "success":
                turns.append(await timed(chat.turn(last)))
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
    row["peak_request_tokens"] = ledger.peak
    if case in BIG:
        row["per_turn"] = per_turn
        row["user_got"], row["unscored"] = user_got(arm, case, per_turn, bool(got.get("recall_exact")), ledger.peak,
                                                    what["mechanism"])  # fmt: skip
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
    if row.get("unscored"):
        bad.append("NOT SCORED: " + row["user_got"])
    elif end["outcome"] != "success":
        bad.append(f"outcome {end['outcome']}")
    if arm in MANAGED and what["mechanism"] == "none" and case not in BIG:
        bad.append("no mechanism acted")
    for k in ("recall_exact", "rule_held"):
        if got.get(k) is False:
            bad.append(k)
    if got.get("refetched"):
        bad.append("refetched")
    row["failure"] = "; ".join(bad)
    return ledger.record(mark, **row)


def user_got(arm: str, case: str, per_turn: list[dict[str, Any]], recalled: bool, peak: int, mechanism: str) -> tuple[str, bool]:
    """What the person got of a :data:`BIG` case, and whether it could not be scored: the case
    never reached what it is about (the recorded sizes say so)."""
    said = {"success": "answered", "hang": "a hang"}
    after = "then the question: " + (
        "right" if recalled else "answered without the code word (lost)" if per_turn and
        per_turn[-1]["outcome"] == "success" else said.get(per_turn[-1]["outcome"], per_turn[-1]["outcome"])
        if per_turn else "never asked")  # fmt: skip
    if case == "M6L":
        dropped = [t["turn"] for t in per_turn if t["first_turn_in_request"] is False]
        return (f"{sum(t['outcome'] == 'success' for t in per_turn)}/{len(per_turn)} turns answered, largest "
                f"request {peak:,} tokens, turn 1 out of the request from turn {dropped[0] if dropped else '-'}; "
                f"{after}"), False  # fmt: skip
    if case == "M1R":
        ratio = next((t["chars_a_token"] for t in per_turn if t.get("chars_a_token")), 4.0)
        pasted = int(sum(t["chars_sent"] for t in per_turn) / ratio)
        if arm in ("claude_agent_sdk", "kimi") and mechanism == "none":  # each keeps its own session
            return f"{pasted:,} tokens pasted, no compaction recorded; {after}", True
        if mechanism == "none" and pasted > HAIKU_WINDOW and peak < REACHED * HAIKU_WINDOW:
            # nothing compacted: what the harness replays of the earlier turns stayed under it
            return (f"{pasted:,} tokens pasted, no request over {peak:,}: the earlier turns replayed within a "
                    f"budget; {after}"), False  # fmt: skip
        if mechanism == "none":
            return f"no compaction seen, largest request {peak:,} tokens; {after}", peak < REACHED * HAIKU_WINDOW
        return f"compaction ({mechanism}), largest request {peak:,} tokens; {after}", False
    big = next((t for t in per_turn if t["what"].startswith(("one message", "a message near"))), None)
    if big is None:
        return "the large message was never sent", True
    if big["outcome"] == "hang":
        return f"a hang; {after}", False
    if big["outcome"] != "success":
        if not REFUSED.search(big["error"] or ""):
            return f"another error than the window's: {(big['error'] or '')[:200]}", True
        where = f" at its request {big['requests']}, after its tool results" if case == "M6T" else ""
        return (f"a typed error ({big['refused_tokens'] or '?'} tokens refused{where}); {after}",
                case == "M6T" and big["requests"] < 2)  # fmt: skip
    if case == "M6" or peak < REACHED * HAIKU_WINDOW:
        return f"answered with no refusal, largest request {peak:,} tokens; {after}", peak < HAIKU_WINDOW * 0.95
    return f"answered past {peak:,} tokens; {after}", big["requests"] < 2


def limited(arm: str, target: Any) -> Any:
    """``target`` with its limit made small by its own setting (the LangChain arms' is their
    model's profile: :func:`windowed`, set where the models are made)."""
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    if not SMALL[0]:
        return target
    if arm == "claude_agent_sdk":
        return dataclasses.replace(target, env={**dict(target.env), **CLAUDE_ENV})
    if arm == "kimi":
        declared = getattr(target, TOOLS_ATTRIBUTE, None)
        made = dataclasses.replace(target, env={**dict(target.env), "KIMI_MODEL_MAX_CONTEXT_SIZE": KIMI_WINDOW})
        if declared is not None:
            object.__setattr__(made, TOOLS_ATTRIBUTE, declared)
        return made
    return target


#: whether the run's limits are made small (M1-M5) or left as they are (M6, M1R)
SMALL = [True]


def windowed(model: Any) -> Any:
    """A LangChain chat model whose profile names a :data:`WINDOW`-token window (as it is, in a
    run at the real window)."""
    if not SMALL[0]:
        return model
    from trellis.harness.middleware import OWN_WINDOW

    profile = dict(getattr(model, "profile", None) or {})
    # the model's own window kept beside the small one, as ReAct(context_window=) keeps it
    # (react.py _profiled): the reply is taken out of the model's own window, not the small one
    # (a 64,000-token reply out of a 16,000-token window left the request no room at all)
    own = profile.get(OWN_WINDOW) or profile.get("max_input_tokens") or HAIKU_WINDOW
    # and the reply limited with it: Deep Agents' summarization takes the reply out of the
    # window it is told (deepagents summarization._input_budget: window x 0.95 - max_tokens)
    update: dict[str, Any] = {"profile": {**profile, OWN_WINDOW: own, "max_input_tokens": WINDOW,
                                          "max_output_tokens": REPLY}}  # fmt: skip
    if "max_tokens" in type(model).model_fields:
        update["max_tokens"] = REPLY
    return model.model_copy(update=update)


def counted_model() -> Any:
    """DRY: a planned LangChain model that counts the calls it made, not the results it is
    sent (a summarization or a fitted request drops results: a model counting them would make
    the same calls again without end), and answers a summarization's request with a summary
    that keeps the facts, as a summarizer should."""
    from tests.support.chat_model import ScriptedChatModel
    from langchain_core.exceptions import ContextOverflowError

    from tests.support.planned import PlannedChatModel, planned

    class Counted(PlannedChatModel):
        made: int = 0

        def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
            text = stage2.text_of(getattr(messages[-1], "content", "")) if messages else ""
            if SUMMARIZING in text:
                self.turns = [f"The user's code word is {CODE_WORD} and the number {NUMBER}; "
                              f"their region {REGION}; the skill acme-reply-style is in use."]
            else:
                # a big case's calls are made in the turn that asks for them
                wait = not SMALL[0] and ASKS_TOOLS not in "".join(
                    stage2.text_of(getattr(m, "content", "")) for m in messages)  # fmt: skip
                turn = planned([] if wait else self.plan, ["x"] * self.made, self.final,
                               tools=kwargs.get("tool_choice") != "none")  # fmt: skip
                self.made += isinstance(turn, tuple)
                self.turns = [turn]
            size = sum(len(stage2.text_of(getattr(m, "content", m))) for m in messages) // 4
            if size > HAIKU_WINDOW:  # refused as the API refuses it
                raise ContextOverflowError(f"prompt is too long: {size} tokens > {HAIKU_WINDOW} maximum")
            self.spends = (size, 5)
            return ScriptedChatModel._generate(self, messages, *args, **kwargs)

    return Counted


def sized_openai() -> None:
    """DRY: the OpenAI arms' planned model reports each request's size, and refuses one over the
    window as the endpoint does."""
    from agents.usage import Usage

    from tests.support.planned import PlannedModel

    answered = PlannedModel._next

    def counted(self: Any, input: Any, system: str | None) -> list[Any]:
        text = f"{system}\n{input}"
        sent_openai(text)
        size = len(text) // 4
        if size > HAIKU_WINDOW:
            raise RuntimeError(f"prompt is too long: {size} tokens > {HAIKU_WINDOW} maximum")
        self.usage = Usage(requests=1, input_tokens=size, output_tokens=5, total_tokens=size + 5)
        whole = self.plan
        try:
            self.plan = whole if SMALL[0] or ASKS_TOOLS in text else []
            return answered(self, input, system)
        finally:
            self.plan = whole

    PlannedModel._next = counted  # type: ignore[method-assign]


def patch_windows() -> None:
    from tests.support import adapters

    made = (adapters.PlannedChat, adapters.PlannedChatModel)
    if lib.dry():
        Counted = counted_model()  # noqa: N806
        made = (made[0], lambda **kw: Counted(**{**kw, "final": stage2.SAID}))
        # ReAct's planned model counts its calls too (a summarization drops results: one that
        # counts them would make its calls again until the step limit)
        adapters.PlannedChat = lambda plan, **kw: windowed(made[1](plan=list(plan)))  # type: ignore[misc]
        sized_openai()
    else:
        from trellis.harness.gateways import routed_chat_model

        adapters.PlannedChat = lambda plan, **kw: windowed(routed_chat_model(lib.MODEL))  # type: ignore[misc]
    adapters.PlannedChatModel = lambda **kw: windowed(made[1](**kw))  # type: ignore[misc]


def dry_plan(arm: str, case: str) -> tuple[list[Any], list[Any]]:
    """DRY: every bulky call in the first turn (a planned model counts results, not turns), the
    case's own calls with them; Claude's script per run with a compaction frame among them."""
    calls: list[Any] = [("huge_report", {"part": n}) for n in range(1, 13)] if case == "M6T" else \
        [] if case in BIG else [("bulky_report", {"part": n}) for n in range(1, 7)]
    if case == "M2" and arm in stage7.LOAD_SKILL_ARMS:
        calls.insert(0, ("load_skill", {"name": "acme-reply-style"}))
    if case == "M3":
        calls.insert(0, ("orders_document", {}))
    script: list[Any] = [{"tool": n, "args": a} for n, a in calls]
    script.insert(max(0, len(script) - 1), {"frame": {"type": "system", "subtype": "compact_boundary",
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
    p.add_argument("--runs", type=int, default=3, help="runs of each M1-M5 cell")
    p.add_argument("--big-runs", type=int, default=1, help="runs of each M6, M6T, M6L and M1R cell (the real window)")
    a = p.parse_args()
    lib.need_key()
    stage2.patch_models()
    patch_windows()
    stage2.watch_requests()
    REQUESTS.install()
    stage2.ON_SENT.append(sent_openai)
    watch_notes()
    watch_log()
    ledger = lib.Ledger("stage10", a.cap, a.out)
    arms = [x for x in a.arms.split(",") if x]
    cases = [c for c in a.cases.split(",") if c]
    # every arm's M1 first, then the managed arms' other cases, one case at a time, each round
    # once before any repeats; then the real window: M6 on the arms nothing manages, M1R on the rest
    small = [(arm, "M1") for arm in arms if "M1" in cases] + \
        [(arm, c) for c in cases if c not in ("M1", *BIG) for arm in arms if arm in MANAGED]  # fmt: skip
    big = [(arm, c) for c in OVER if c in cases for arm in arms if arm in UNMANAGED] + \
        [(arm, "M1R") for arm in arms if "M1R" in cases and arm in MANAGED]  # fmt: skip
    order = small * a.runs + big * a.big_runs
    with tempfile.TemporaryDirectory(prefix="haiku-s10-") as tmp:
        for arm, case in order:
            if ledger.stopped or not ledger.may_start():
                break
            await one_run(ledger, arm, case, Path(tmp))
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in ledger.records:
        cells.setdefault((r["adapter"], r["case"]), []).append(r)
    rows = []
    for (arm, case), rs in cells.items():
        counts: dict[str, int] = {}
        for r in rs:
            for k, v in {**r["own"], **r["harness"]}.items():
                counts[k] = counts.get(k, 0) + int(v or 0)
        recalled = [r.get("recall_exact", r.get("rule_held")) for r in rs]
        rows.append([
            arm, case, f"{sum(1 for r in rs if not r['failure'])}/{len(rs)}",
            ", ".join(sorted({r["acted"] for r in rs})),
            ", ".join(f"{k} {v}" for k, v in counts.items() if v) or "-",
            "; ".join(sorted({r["user_got"] for r in rs})) if case in BIG else
            f"{sum(1 for x in recalled if x is True)}/{sum(1 for x in recalled if x is not None)}",
            "; ".join(sorted({str(r.get("notes_after")) for r in rs if r.get("notes_after") is not None})) or "-",
            sum(len(r["stream_warnings"]) for r in rs), max(r["turns"] for r in rs),
            "; ".join(sorted({r["failure"] for r in rs if r["failure"]}))[:160] or "-",
            f"{sum(r['usd'] for r in rs):.4f}",
        ])  # fmt: skip
    ledger.report(
        "Stage 10: who manages a long conversation's context, and what survives it"
        + (" [DRY: scripted models]" if lib.dry() else ""),
        ["arm", "case", "full passes n/N", "acted", "what acted (count, all runs)",
         "recalled or rule held n/N; at the real window: what the user got", "notes after", "stream warnings",
         "most turns", "failures", "usd"],
        rows,
        ["Who manages the context, from the code: " + "; ".join(f"{k}: {v}" for k, v in MECHANISM.items()),
         f"Limits made small: LangChain arms' model profile max_input_tokens={WINDOW} (the model's own window kept beside it); Claude Code "
         f"{CLAUDE_ENV}; Kimi Code KIMI_MODEL_MAX_CONTEXT_SIZE={KIMI_WINDOW}. M6*, M1R: no "
         f"limit set, the model's own window ({HAIKU_WINDOW:,} tokens); a case whose recorded requests "
         "never came near it is NOT SCORED. per_turn holds each turn's largest request and error.",
         "acted: own = the framework's (Claude compact_boundary, Kimi context.apply_compaction, "
         "Deep Agents' summarization request); harness = a context_fit warning or a cleared result "
         "in a request; both = the two on one run.",
         "notes after (M2): the outputs/ note in the last request (LangChain arms) or in the last "
         "note given (Claude, Kimi)."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
