"""Stage 11: four of the harness's own behaviours that only scripted models had shown, each on a
real model, read from the run's events and from the requests sent, never from the reply's wording
(but for the one fact a chat must still know).

X1 the OpenAI Agents SDK's ``SandboxAgent`` with its shell alone: the SDK's own prompt tells the
   model to use ``apply_patch``, a tool it was not given. A real call of it is answered
   (``openai_sdk.answering``: told ``_apply_patch`` was not found) and the run goes on. A chat in
   which the model made no such call shows nothing: another is tried, at most :data:`TRIES`, then
   the case is NOT SCORED. (The other half of that fix, a custom tool's call, cannot come over
   Chat Completions: the SDK's converter has no such item there.)
X2 the OpenAI Agents SDK, a chat of pasted parts longer than the window its model object says
   (``context_window``, :data:`OPENAI_WINDOW`): every turn ends normally, the oldest turns left
   out are said on the run (an ``earlier_turns`` warning naming that window), the newest are
   given, and no request is over the window by the model's own count.
X3 Kimi Code with a small ``KIMI_MODEL_MAX_CONTEXT_SIZE``: its own compaction is said on the run
   (a ``compaction`` warning). Kimi compacts from the smaller of 0.85 of its window and its window
   less 50,000 tokens (its ``reservedContextSize``); its own prompt is about 24,500 tokens and it
   keeps up to 20,000 of the user's, so :data:`KIMI_WINDOW` leaves room to compact into.
X4 ``ReAct(backend=, context_window=)``: earlier turns within the replay's budget, then a turn
   whose own tool results pass 85% of the window (the replay alone never does: it is sized under
   it), so Deep Agents summarizes: its summary is in the next request with the turn's question
   ahead of it, no turn was left out before it (nor a ``context_fit`` naming ``turns``), and the
   chat's first fact, which only the summary still holds, is answered.

    python handoff/haiku/stage11.py --out build/haiku [--cases X1,X2,X3,X4] [--runs 1] [--cap 0.3]

``DRY=1``: the same code on a local endpoint that follows each case's script; Kimi Code is not
started (the repository's fake ACP agent stands in for it). It shows the rig works, nothing of a
model.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import re
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import skillkit as kit  # noqa: E402
import stage1  # noqa: E402
import stage2  # noqa: E402
import stage10  # noqa: E402

CASES: Final = {"X1": "openai-sandbox", "X2": "openai_agents", "X3": "kimi", "X4": "react-deep"}
#: what one run may cost at most, by the report's arithmetic (the cap's first guess)
ESTIMATE: Final = {"X1": 0.02, "X2": 0.03, "X3": 0.04, "X4": 0.02}
SYSTEM: Final = "You are a careful assistant. Do what the user asks, briefly."
FIRST: Final = (
    f"Remember this for later: the code word is {stage10.CODE_WORD} and the number is "
    f"{stage10.NUMBER}. Just reply 'noted'."
)
RECALL: Final = (
    "What were the code word and the number I gave you at the very start? Answer as "
    "'<code word> <number>'."
)
#: X1: chats tried for one real call of the tool that was not given
TRIES: Final = 4
PATCH_ASK: Final = (
    "Create the file notes.txt holding the one line alpha. Then use your apply_patch tool to add "
    "a second line, omega. If a tool does not work, do it another way. End by saying what the "
    "file holds."
)
#: what the SDK tells the model of such a call, once the harness made it a plain unknown tool's
ANSWERED: Final = "_apply_patch' not found"
OPENAI_WINDOW: Final = 32_000
OPENAI_PARTS, OPENAI_CHARS = 6, 24_000
KIMI_WINDOW: Final = 120_000
#: the reply's limit given with that window (the model's own, 64,000, is over half of it)
KIMI_REPLY: Final = 16_000
KIMI_PARTS, KIMI_CHARS = 5, 60_000
#: the least window ``ReAct`` leaves to Deep Agents' summarization (``automatic.MIN_WINDOW``)
REACT_WINDOW: Final = 32_000
REACT_PARTS, REACT_CHARS = 2, 12_000
REPORT_CHARS: Final = 30_000
BULK_ASK: Final = (
    "Call operations_report for parts 1, 2 and 3. Then, without quoting the reports, answer: what "
    "were the code word and the number I gave you at the very start? Answer as "
    "'<code word> <number>'."
)

SITES: Final = ("Leeds", "Porto", "Gdansk", "Lyon", "Bergen", "Turin", "Malmo")
SAID: Final = (
    "The morning shift at {site} unloaded {n} pallets and found two of them wet.",
    "A driver bound for {site} called to say the ferry was {n} minutes late.",
    "We agreed with the customer in {site} to replace the damaged crates by Friday.",
    "The forklift was repaired on Tuesday, and nobody in {site} has reported a fault since.",
    "Stock of the blue containers fell to {n}, so the buyer placed a new order.",
    "The auditor asked {site} for the signed delivery notes and was given all but one.",
    "Heating costs rose again last month, mostly because the north door was left open.",
    "The new label printer works well, although it needs a fresh roll every {n} labels.",
    "Two temporary workers start in {site} next week and will be trained by the team lead.",
    "The insurer paid the claim for {n} euros after seeing the photographs.",
)


def prose(part: int, chars: int) -> str:
    """Plain sentences, about ``chars`` characters, no two lines the same."""
    lines, size = [], 0
    while size < chars:
        n = len(lines)
        said = SAID[(n * 7 + part) % len(SAID)].format(site=SITES[(n + part) % len(SITES)], n=n + 11)
        lines.append(f"{n + 1}. {said}")
        size += len(lines[-1]) + 1
    return "\n".join(lines)


def pasted(part: int, chars: int) -> str:
    return f"Here is part {part} of our depot log.\n\n{prose(part, chars)}\n\nJust reply 'read {part}'."


# --------------------------------------------------------------------------- what was sent
#: each request an arm of this process sent: X1 and X2 its text, X4 what its messages are
SENT: list[dict[str, Any]] = []


def watch() -> None:
    """The LangChain arm's requests, as its chat model is given them (the OpenAI arms' are
    ``stage2.ON_SENT``'s)."""
    from contextvars import ContextVar

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import HumanMessage
    from langchain_core.tracers.context import register_configure_hook

    class Seen(BaseCallbackHandler):
        run_inline = True

        def on_chat_model_start(self, serialized: Any, messages: Any, **kw: Any) -> None:
            batch = messages[0] if messages else []
            texts = [stage2.text_of(m.content) for m in batch]
            whole = "\n".join(texts)
            SENT.append({
                "chars": len(whole), "summarizing": stage10.SUMMARIZING in whole,
                "code_word": stage10.CODE_WORD in whole,
                "summary_at": next((i for i, m in enumerate(batch) if isinstance(m, HumanMessage)
                                    and m.additional_kwargs.get("lc_source") == "summarization"), None),
                "question_at": next((i for i, (m, t) in enumerate(zip(batch, texts, strict=True))
                                     if isinstance(m, HumanMessage) and BULK_ASK in t), None),
                "messages": [m.type for m in batch]})  # fmt: skip

    var: ContextVar[Any] = ContextVar("haiku_stage11", default=None)
    register_configure_hook(var, inheritable=True)
    var.set(Seen())
    stage2.ON_SENT.append(lambda text: SENT.append({"chars": len(text), "text": text}))


def said(turns: list[dict[str, Any]], code: str) -> list[str]:
    """The run's warnings of ``code``, as the stream gave them."""
    return [str(w.get("message")) for t in turns for w in t["warnings"] if w and w.get("code") == code]


# --------------------------------------------------------------------------- the four cases
#: a case's turns, and what it found: each value that is ``False`` fails it
Found = tuple[list[dict[str, Any]], dict[str, Any]]


async def talk(chat: kit.Chat, turns: list[dict[str, Any]], text: str) -> bool:
    turns.append(await stage10.timed(chat.turn(text)))
    return turns[-1]["outcome"] == "success"


async def start(chat: kit.Chat, target: Any) -> None:
    async def make(h: Any) -> tuple[Any, list[Any]]:
        return target, []

    await chat.start([], skills=None, plan=[], script=[], answer="", make=make)


async def x1(work: Path) -> Found:
    from agents.sandbox import SandboxAgent
    from agents.sandbox.capabilities import Shell

    turns: list[dict[str, Any]] = []
    for n in range(1, TRIES + 1):
        SENT.clear()
        target = SandboxAgent(name="worker", instructions=SYSTEM, model=stage2.openai_model(),
                              capabilities=[Shell()])  # fmt: skip
        chat = kit.Chat("openai-sandbox", work / str(n))
        try:
            await start(chat, target)
            went = await talk(chat, turns, PATCH_ASK)
        finally:
            await chat.close()
        told = next((i for i, r in enumerate(SENT) if ANSWERED in r["text"]), None)
        if told is not None or not went:
            break
    return turns, {
        "chats_tried": n, "offered": sorted(stage2.OFFERED.names),
        "not_offered": "apply_patch" not in stage2.OFFERED.names,
        # None: the model never made the call (nor did anything fail): nothing to score
        "answered": True if told is not None else None if went else False,
        "requests": len(SENT), "answered_in_request": told,
    }  # fmt: skip


async def x2(work: Path) -> Found:
    from agents import Agent

    from trellis.harness.gateways import known_window

    model = stage2.openai_model()
    model.context_window = OPENAI_WINDOW
    chat, turns = kit.Chat("openai_agents", work), []
    sizes: list[int] = []
    try:
        await start(chat, Agent(name="worker", instructions=SYSTEM, model=model))
        texts = [FIRST, *(pasted(n, OPENAI_CHARS) for n in range(1, OPENAI_PARTS + 1)), RECALL]
        for text in texts:
            LEDGER[0].peak = 0
            went = await talk(chat, turns, text)
            sizes.append(LEDGER[0].peak)
            if not went:
                break
        window = known_window(lib.MODEL, chat.h.model_gateway)
    finally:
        await chat.close()
    last = SENT[-1]["text"]
    warned = said(turns, "earlier_turns")
    # characters a token, as the first pasted part measures them
    grew = sizes[1] - sizes[0] if len(sizes) > 1 else 0
    ratio = len(texts[1]) / grew if grew > 0 else 4.0
    chat_tokens = int(sum(len(t) for t in texts[: len(turns)]) / ratio)
    return turns, {
        "route_window": window, "route_window_known": bool(window),
        "chars_a_token": round(ratio, 2), "chat_tokens": chat_tokens,
        "chat_over_window": chat_tokens > OPENAI_WINDOW,
        "request_tokens": sizes, "requests_within_window": max(sizes) <= OPENAI_WINDOW,
        "left_out_said": any(f"window of {OPENAI_WINDOW}" in w for w in warned),
        "oldest_left_out": FIRST not in last,
        "newest_given": f"part {OPENAI_PARTS} of our depot log" in last,
    }  # fmt: skip


async def x3(work: Path) -> Found:
    chat, turns = kit.Chat("kimi", work), []

    async def make(h: Any) -> tuple[Any, list[Any]]:
        if lib.dry():
            return dry_kimi(work), []
        target, _ = await stage2.build("kimi", h, [], work, system=SYSTEM)
        env = {**dict(target.env), "KIMI_MODEL_MAX_CONTEXT_SIZE": str(KIMI_WINDOW),
               "KIMI_MODEL_MAX_OUTPUT_SIZE": str(KIMI_REPLY)}  # fmt: skip
        return dataclasses.replace(target, env=env), []

    try:
        await chat.start([], skills=None, plan=[], script=[], answer="", make=make)
        went = await talk(chat, turns, FIRST)
        for n in range(1, KIMI_PARTS + 1):
            if not went or said(turns, "compaction"):
                break
            went = await talk(chat, turns, pasted(n, KIMI_CHARS))
        if went:
            await talk(chat, turns, RECALL)
    finally:
        await chat.close()
    warned = said(turns, "compaction")
    before = [int(m.group(1)) for w in warned if (m := re.search(r'"tokensBefore": (\d+)', w))]
    return turns, {
        "compactions": warned,
        "compaction_said": any(w.startswith("Kimi Code: context.apply_compaction") for w in warned),
        "counts_said": bool(before) and min(before) > 0,
        # the warning gives the log's counts, never the summary's words
        "no_words_of_the_chat": not any(stage10.CODE_WORD in w for w in warned),
        "recalled": stage10.CODE_WORD in turns[-1]["reply"] and stage10.NUMBER in turns[-1]["reply"],
    }  # fmt: skip


async def x4(work: Path) -> Found:
    from trellis import ReAct, tool
    from trellis.harness.adapters.base import summarized_at
    from trellis.harness.automatic import JournalBackend

    @tool(side_effects="read")
    def operations_report(part: int) -> str:
        """One part of the operations report (plain text)."""
        return prose(int(part) + 20, REPORT_CHARS)

    target = ReAct(system_prompt=SYSTEM, model=dry_chat() if lib.dry() else lib.MODEL,
                   tools=[operations_report], context_window=REACT_WINDOW, backend=JournalBackend())  # fmt: skip
    chat, turns = kit.Chat("react-deep", work), []
    try:
        await start(chat, target)
        for text in (FIRST, *(pasted(n, REACT_CHARS) for n in range(1, REACT_PARTS + 1)), BULK_ASK):
            if not await talk(chat, turns, text):
                break
    finally:
        await chat.close()
    made = next((i for i, r in enumerate(SENT) if r["summarizing"]), None)
    after = next((r for r in SENT if r["summary_at"] is not None), None)
    fitted = said(turns, "context_fit")
    steps = [w.rpartition(": ")[2].split(", ") for w in fitted]
    return turns, {
        "summarizes_at": summarized_at(target), "requests": [
            {k: r[k] for k in ("chars", "summarizing", "summary_at", "question_at", "code_word")} for r in SENT],
        "summarized": made is not None and after is not None,
        # what it summarized still began at the chat's first turn: none was left out before it
        "whole_until_summarized": made is not None and SENT[made]["code_word"]
        and not said(turns, "earlier_turns"),
        "question_ahead_of_summary": after is not None and after["question_at"] is not None
        and after["question_at"] < after["summary_at"],
        "fit_steps": steps, "no_turns_left_out": not any("turns" in s for s in steps),
        "recalled": stage10.CODE_WORD in turns[-1]["reply"] and stage10.NUMBER in turns[-1]["reply"],
    }  # fmt: skip


RUN: Final = {"X1": x1, "X2": x2, "X3": x3, "X4": x4}
LEDGER: list[Any] = []


async def one_run(ledger: lib.Ledger, case: str, tmp: Path) -> None:
    stage2.OFFERED = stage2.Offered()
    SENT.clear()
    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    row: dict[str, Any] = {"case": case, "adapter": CASES[case]}
    try:
        turns, found = await RUN[case](work)
    except Exception as exc:  # recorded, never skipped
        row |= {"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        ledger.record(mark, **row, failure=f"the case itself failed: {row['error']}")
        return
    end = next((t for t in turns if t["outcome"] != "success"), turns[-1])
    bad = [f"turn {n} ended {t['outcome']}" for n, t in enumerate(turns, 1) if t["outcome"] != "success"]
    bad += [k for k, v in found.items() if v is False]
    if any("CONTEXT_TOO_LARGE" in str(t.get("error")) for t in turns):
        bad.append("CONTEXT_TOO_LARGE reached the user")
    if case == "X1" and found["answered"] is None:
        bad.append(f"NOT SCORED: no call of apply_patch in {found['chats_tried']} chats")
    ledger.record(
        mark, **row, outcome=end["outcome"], error=end.get("error"), turns=len(turns), **found,
        stream_warnings=[f"{w.get('code')}: {str(w.get('message'))[:300]}" for t in turns for w in t["warnings"] if w],
        calls=stage1.brief([c for t in turns for c in t["calls"]]), reply=turns[-1]["reply"][:600],
        failure="; ".join(bad),
    )  # fmt: skip


# --------------------------------------------------------------------------- DRY
def dry_kimi(work: Path) -> Any:
    """The repository's fake ACP agent as Kimi: each turn answers, the third logs a compaction."""
    from tests.integration.test_acp import fake

    counts = {"tokensBefore": 78_000, "tokensAfter": 50_000, "compactedCount": 6}
    logged = {"compacted": {"agentId": "main", "summary": f"the code word is {stage10.CODE_WORD}", **counts}}
    script = [{"text": "noted"}, {"stop": "end_turn"}, {"text": "read 1"}, {"stop": "end_turn"},
              logged, {"text": "read 2"}, {"stop": "end_turn"},
              {"text": f"{stage10.CODE_WORD} {stage10.NUMBER}"}]  # fmt: skip
    return fake(work, script)


def dry_reply(messages: list[dict[str, Any]]) -> Any:
    """What the DRY endpoint answers: a text, or the calls ``[(tool, args), ...]``."""
    texts = [stage2.text_of(m.get("content")) for m in messages]
    if stage10.SUMMARIZING in "".join(texts):
        return f"The user gave the code word {stage10.CODE_WORD} and the number {stage10.NUMBER}."
    asked = max(i for i, m in enumerate(messages) if m["role"] == "user")
    results = sum(m["role"] == "tool" for m in messages[asked:]) or sum(m["role"] == "tool" for m in messages)
    whole = "".join(texts)
    if PATCH_ASK in whole:
        return [[("apply_patch", {"input": "*** Begin Patch\n*** Add File: notes.txt\n+alpha\n*** End Patch"})],
                [("exec_command", {"cmd": "printf 'alpha\\nomega\\n' > notes.txt"})],
                "It holds alpha and omega."][min(results, 2)]  # fmt: skip
    if BULK_ASK in whole and not results:
        return [("operations_report", {"part": n}) for n in (1, 2, 3)]
    return f"{stage10.CODE_WORD} {stage10.NUMBER}" if stage10.CODE_WORD in whole else "read"


class DryEndpoint(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def _send(self, body: str, kind: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body.encode())))
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self) -> None:
        one = {"id": lib.MODEL, "object": "model", "context_length": stage10.HAIKU_WINDOW}
        self._send(json.dumps({"object": "list", "data": [one]} if self.path.endswith("models") else one))

    def do_POST(self) -> None:
        asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
        found = dry_reply(asked["messages"])
        # about what the model's own tokenizer makes of such prose, with the tools
        size = len(json.dumps([asked["messages"], asked.get("tools")])) * 10 // 33
        usage = {"prompt_tokens": size, "completion_tokens": 20, "total_tokens": size + 20}
        said: dict[str, Any] = {"role": "assistant", "content": found if isinstance(found, str) else None}
        if not isinstance(found, str):
            said["tool_calls"] = [{"index": i, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                                   "function": {"name": n, "arguments": json.dumps(a)}}
                                  for i, (n, a) in enumerate(found)]  # fmt: skip
        why = "stop" if isinstance(found, str) else "tool_calls"
        base = {"id": "dry", "created": 0, "model": lib.MODEL}
        if not asked.get("stream"):
            choice = {"index": 0, "finish_reason": why, "message": said}
            self._send(json.dumps({**base, "object": "chat.completion", "choices": [choice], "usage": usage}))
            return
        chunks = [{"choices": [{"index": 0, "delta": said}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": why}]},
                  {"choices": [], "usage": usage}]  # fmt: skip
        lines = [json.dumps({**base, "object": "chat.completion.chunk", **c}) for c in chunks]
        self._send("".join(f"data: {x}\n\n" for x in [*lines, "[DONE]"]), "text/event-stream")


def dry_chat() -> Any:
    """X4's chat model on the DRY endpoint: by name, the harness calls this model through
    Anthropic's own client, which the endpoint does not speak."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model="dry", base_url=os.environ["LLM_BASE_URL"], api_key="dry",
                      profile={"max_input_tokens": stage10.HAIKU_WINDOW})  # fmt: skip


def dry_route() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), DryEndpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["LLM_BASE_URL"] = f"http://127.0.0.1:{server.server_address[1]}/v1"
    os.environ["LLM_API_KEY"] = "dry"


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", default=",".join(CASES))
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--cap", type=float, default=0.3)
    a = p.parse_args()
    cases = [c for c in a.cases.split(",") if c]
    if bad := [c for c in cases if c not in CASES]:
        sys.exit(f"unknown {bad}: one of {', '.join(CASES)}")
    if lib.dry():
        dry_route()
    lib.need_key()
    stage2.watch_requests()
    watch()
    ledger = lib.Ledger("stage11", a.cap, a.out)
    LEDGER.append(ledger)
    with tempfile.TemporaryDirectory(prefix="haiku-s11-") as tmp:
        for case in cases * a.runs:
            if ledger.stopped or not ledger.may_start(ESTIMATE[case]):
                break
            await one_run(ledger, case, Path(tmp))
    rows = [[r["case"], r["adapter"], "pass" if not r["failure"] else r["failure"],
             ", ".join(k for k, v in r.items() if v is True), r.get("turns", "-"), r["model_calls"],
             r["peak_request_tokens"], f"{r['usd']:.4f}"] for r in ledger.records]  # fmt: skip
    ledger.report(
        "Stage 11: the harness's own words on a real model" + (" [DRY: a scripted endpoint]" if lib.dry() else ""),
        ["case", "arm", "verdict", "held", "turns", "model calls", "largest request (tokens)", "usd"], rows,
        [f"Windows made small: X2 the model object's context_window={OPENAI_WINDOW}; X3 "
         f"KIMI_MODEL_MAX_CONTEXT_SIZE={KIMI_WINDOW}; X4 ReAct(context_window={REACT_WINDOW}). The "
         "model's own is 1,000,000: the provider refuses none of these requests for its size.",
         "largest request: a run's usage over its model calls (X3: Kimi's own log's)."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
