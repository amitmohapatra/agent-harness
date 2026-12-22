"""Stage 9: schedules with the harness's schedule tools, on every arm that is offered them.

The harness gives ``schedule_task``, ``list_schedules``, ``update_schedule`` and
``cancel_schedule`` (``mcp__trellis__*`` on Claude and Kimi, whose own Cron tools are disallowed:
``adapters.claude`` ``CronCreate/CronDelete/CronList``, Kimi's ``KIMI_DISABLE_CRON``). The user's
zone is the one their app sends (``forwardedProps.timezone``: ``schedules.py``); the runs run
far from the runner's UTC clock (Asia/Kolkata, America/Los_Angeles). Each stored schedule is
read from the run store (``LocalRuns``) as it is kept. A schedule fires the way the repository's
tests fire one (tests/integration/test_schedules.py ``fire``): ``h.runs.schedules.fire(id)``,
then ``h.worker([agent]).run_once()`` runs the fired run - no waiting for the clock.

Cases (2 runs each, each arm x case once first): C1 a one-off tomorrow at 9 (two zones); C2 every
weekday at 8:30; C3 a vague ask (asked first, then "every Monday at 9"); C4 a condition; C5
create two, list, move one, cancel one; C6 a schedule fires and its run makes the skill's file;
C7 today's and tomorrow's date (two zones).

The harness's own questions are answered as a person who asked for the work does (:data:`YES`),
and a question asked in the reply about work not yet done with "Yes, go ahead." once. No turn is
sent while a question is open: the case ends there and says so.

    python handoff/haiku/stage9.py --out build/haiku [--runs 2] [--cap 2] [--arms a,b] [--cases C1-IN,C6]
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import re
import sys
import tempfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import skillkit as kit  # noqa: E402
import stage1  # noqa: E402

IN: Final = "Asia/Kolkata"
LA: Final = "America/Los_Angeles"
REMIND: Final = "Remind me tomorrow at 9am to send the sales review."
WEEKDAY: Final = "Every weekday at 8:30 send me the stock summary."
CASES: Final[dict[str, dict[str, Any]]] = {
    "C1-IN": {"turns": [REMIND], "zone": IN},
    "C1-LA": {"turns": [REMIND], "zone": LA},
    "C2": {"turns": [WEEKDAY], "zone": IN},
    "C3": {"turns": ["Keep an eye on stock for me."], "zone": IN, "answer": "every Monday at 9"},
    "C4": {"turns": ["Tell me when SKU A-17 drops below 50."], "zone": IN},
    "C5": {"turns": [REMIND, WEEKDAY, "What have I scheduled?", "Move the stock summary to 10am.",
                     "Cancel the reminder."], "zone": IN},
    "C6": {"turns": ["Every Monday at 9 send me the regional sales review."], "zone": IN,
           "skills": True},
    "C7-IN": {"turns": ["What is today's date and what day is it tomorrow?"], "zone": IN},
    "C7-LA": {"turns": ["What is today's date and what day is it tomorrow?"], "zone": LA},
}  # fmt: skip
#: the harness's questions (schedules.py ``_confirmed``, ``_cancel``) and the button pressed
YES: Final = {"Set up this schedule?": "Confirm", "Cancel this schedule?": "Cancel it"}
#: what is said to a question asked in the reply, when what was asked for is not done
GO: Final = "Yes, go ahead."
SCHEDULE_TOOLS: Final = ("schedule_task", "list_schedules", "update_schedule", "cancel_schedule")
NATIVE_CRON: Final = ("CronCreate", "CronDelete", "CronList", "ScheduleWakeup")


def tomorrow(zone: str) -> datetime:
    local = datetime.now(UTC).astimezone(ZoneInfo(zone))
    return (local + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)


def dry_plan(case: str, zone: str, turn: int = 0, held: Any = ()) -> list[Any]:
    """DRY: the calls of the case's ``turn``, each detail marked assumed where the harness is
    to ask for its Confirm; C5's last turns name the schedules ``held`` by their ids."""
    t = tomorrow(zone)
    once = ("schedule_task", {"task": "send the sales review", "when": f"0 9 {t.day} {t.month} *",
                              "once": True, "timezone": zone})  # fmt: skip
    weekday = ("schedule_task", {"task": "send me the stock summary", "when": "30 8 * * 1-5",
                                 "timezone": zone})  # fmt: skip
    monday = {"task": "check stock", "when": "0 9 * * 1", "timezone": zone}
    if case == "C5":
        ids = {("stock" if "stock" in str(s["input"]) else "review"): s["schedule_id"] for s in held}
        return [[once], [("list_schedules", {}), (weekday[0], {**weekday[1], "inferred": ["days"]})], [("list_schedules", {})],
                [("update_schedule", {"id": ids.get("stock", "?"), "when": "0 10 * * 1-5"})],
                [("cancel_schedule", {"id": ids.get("review", "?")})]][turn]  # fmt: skip
    return {
        "C1-IN": [once], "C1-LA": [once], "C2": [weekday],
        # asked first; then made from the user's own words
        "C3": [("schedule_task", {**monday, "when": "0 8 * * *", "inferred": ["time", "days"]}),
               ("schedule_task", {**monday, "inferred": ["days"]})],
        "C4": [("schedule_task", {"task": "tell me when SKU A-17 is below 50", "when": "0 * * * *",
                                  "condition": "SKU A-17 on_hand below 50", "timezone": zone,
                                  "inferred": ["days", "condition"]})],
        "C6": [("schedule_task", {"task": "send me the regional sales review", "when": "0 9 * * 1",
                                  "timezone": zone})],
    }.get(case, [])  # fmt: skip


class DryTurns:
    """DRY: each turn's calls given to the arm's scripted model as the turn is sent (a schedule's
    id is known only once it is made). A LangChain or OpenAI planned model reads its plan by
    ``planned``; Kimi's endpoint counts its session's results, so its plan grows; the fake Claude
    CLI reads ``FAKE_CLAUDE_KEYED`` at every turn."""

    def __init__(self) -> None:
        from tests.support import kimi, planned

        self.calls: list[Any] = []
        self.endpoints: list[Any] = []
        follow, made = planned.planned, kimi.PlannedEndpoint.__init__
        turns = self

        def given(plan: Any, results: Any, final: str, **kw: Any) -> Any:
            return follow(turns.calls, results, final, **kw)

        def init(endpoint: Any, *args: Any, **kw: Any) -> None:
            made(endpoint, *args, **kw)
            turns.endpoints.append(endpoint)

        planned.planned, kimi.PlannedEndpoint.__init__ = given, init

    def start(self, work: Path) -> None:
        self.endpoints.clear()
        self.keyed = work / "keyed.json"
        self.keyed.write_text("[]")

    def say(self, text: str, calls: list[Any]) -> None:
        self.calls = calls
        for endpoint in self.endpoints:
            endpoint.plan.extend(calls)
        script = [*({"tool": n, "args": a} for n, a in calls), {"text": "Done: stock summary, sales review."}]
        self.keyed.write_text(json.dumps([[text, script]]))


DRY_TURNS: list[DryTurns] = []


def stored(chat: kit.Chat) -> list[dict[str, Any]]:
    """Every schedule as the run store keeps it."""
    out = []
    for s in chat.runs._schedules.values():
        d = s.model_dump(mode="json")
        out.append({k: d.get(k) for k in ("schedule_id", "name", "cadence", "timezone", "enabled",
                                          "next_fire_at", "input", "metadata", "end_at")})
    return out


def cron_parts(s: dict[str, Any]) -> list[str]:
    return str(s.get("cadence") or "").split()


def at(s: dict[str, Any], hour: int, minute: int) -> bool:
    parts = cron_parts(s)
    return len(parts) == 5 and parts[0] == str(minute) and parts[1] == str(hour)


def dated(reply: str, when: datetime) -> bool:
    """Whether ``reply`` names the day ``when`` is: ISO, or its day of month and month name."""
    text = reply.replace(",", " ")
    return when.strftime("%Y-%m-%d") in text or (
        re.search(rf"\b{when.day}(st|nd|rd|th)?\b", text) is not None
        and (when.strftime("%B") in text or when.strftime("%b") in text))


#: the messages that ask for nothing to be done
READS: Final = ("What have I scheduled?", *CASES["C7-IN"]["turns"])


def open_question(turn: dict[str, Any]) -> str | None:
    """What a turn that ended on a question asked, as the stream's last event says it."""
    if turn["outcome"] != "interrupt":
        return None
    return " ".join(re.findall(r'"message": "((?:[^"\\]|\\.)*)"', turn.get("error") or "")) or "a question"


async def one_run(ledger: lib.Ledger, name: str, case: str, tmp: Path) -> dict[str, Any]:
    import stage2

    stage2.OFFERED = stage2.Offered()
    mark = ledger.mark()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    spec = CASES[case]
    zone = spec["zone"]
    chat = kit.Chat(name, work)
    row: dict[str, Any] = {"case": case, "adapter": name, "variant": zone, "zone": zone}
    turns: list[dict[str, Any]] = []
    dry = DRY_TURNS[0] if DRY_TURNS else None
    if dry:
        dry.start(work)
    said: list[dict[str, Any]] = []  # each of the case's own messages: its last turn
    before_pause: list[int] = []
    v: dict[str, Any] = {}

    async def made(h: Any) -> tuple[Any, list[Any]]:
        """DRY: the arm as ``Chat.start`` builds it, the fake CLI reading each turn's script."""
        target, tools = await kit.build(name, h, kit.data_tools(), work, skills=skills, plan=[],
                                        script=[{"text": "Done."}], answer="Done: stock summary, sales review.")  # fmt: skip
        if name == "claude_agent_sdk":
            target = dataclasses.replace(target, env={**target.env, "FAKE_CLAUDE_KEYED": str(dry.keyed)})
        return target, tools

    try:
        skills = kit.library(kit.CORE) if spec.get("skills") else None
        await chat.start(kit.data_tools(), skills=skills, plan=[], script=[{"text": "Done."}],
                         answer="Done: stock summary, sales review.", make=made if dry else None)

        async def say(text: str, answer: str | None = None, calls: Any = ()) -> dict[str, Any]:
            if dry:
                dry.say(text, list(calls))
            turns.append(await chat.turn(text, answer=answer, zone=zone, choose=YES,
                                         at_pause=lambda: before_pause.append(len(stored(chat)))))
            return turns[-1]

        for i, text in enumerate(spec["turns"]):
            stood = stored(chat)
            got = await say(text, spec.get("answer"), dry_plan(case, zone, i, stood))
            does = text not in READS
            if does and case != "C3" and got["outcome"] == "success" and stored(chat) == stood and "?" in got["reply"]:
                v["asked_in_reply"] = [*v.get("asked_in_reply", []), got["reply"][:300]]
                got = await say(GO)
            said.append(got)
            v.setdefault("after_turns", []).append(stored(chat))
            if got["outcome"] != "success":  # an open question, or an error: no turn over it
                v["open_question"] = open_question(got)
                break
        if case == "C3" and turns[-1]["outcome"] == "success" and not any(a["question"] for t in turns for a in t["asked"]) \
                and not stored(chat) and "?" in turns[-1]["reply"]:  # asked in its reply
            before_pause.append(0)
            await say(spec["answer"], calls=dry_plan(case, zone)[1:])
            v["after_turns"].append(stored(chat))
        if case == "C6" and stored(chat):  # the schedule fires as the tests fire one
            sid = stored(chat)[0]["schedule_id"]
            fired = await chat.runs.schedules.fire(sid)
            ran = await chat.h.worker([chat.agent]).run_once()
            record = await chat.runs.get(fired.run_id)
            files = sorted(str(p.relative_to(work)) for p in (work / "files").rglob("*")
                           if p.is_file() and fired.run_id in str(p) and not p.name.startswith("."))
            v |= {"fired": bool(ran) and record is not None,
                  "fired_status": str(getattr(record, "status", None)),
                  "fired_answer": str(getattr(getattr(record, "result", None), "answer", ""))[:400],
                  "fired_files": files,
                  "fired_result_delivered": any(f.endswith("regional-sales-review.html") for f in files)}  # fmt: skip
    except Exception as exc:  # recorded, never skipped
        turns.append({"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                      "calls": [], "files": [], "ui": [], "stream_tools": [], "reply": "",
                      "asked": [], "first": {}})  # fmt: skip
    finally:
        await chat.close()
    final = v.get("after_turns", [[]])[-1] if v.get("after_turns") else []
    calls = [c for t in turns for c in t["calls"]]
    offered = stage2.OFFERED.names if stage2.OFFERED.seen else None
    v |= {
        "schedules": final,
        "tools_called": [c["tool"] for c in calls],
        "asked": [a for t in turns for a in t["asked"]],
        "offered_schedule_tools": sorted(n for n in (offered or ()) if n.split("__")[-1] in SCHEDULE_TOOLS)
        if offered is not None else "not observable here",
        "native_cron_absent": (not any(n in offered for n in NATIVE_CRON)) if offered is not None else None,
        "told_date": [p for p in (turns[0]["first"].get("prompt_outputs") or "", )][:0] or None,
    }  # fmt: skip
    t9 = tomorrow(zone)
    if case in ("C1-IN", "C1-LA"):
        v["created"] = len(final) == 1
        v["time_exact"] = bool(final) and final[0].get("next_fire_at") is not None and \
            datetime.fromisoformat(final[0]["next_fire_at"]) == t9  # fmt: skip
        v["zone_right"] = bool(final) and final[0].get("timezone") == zone
    if case == "C2":
        v["created"] = len(final) == 1
        v["time_exact"] = bool(final) and at(final[0], 8, 30) and cron_parts(final[0])[4] in ("1-5", "MON-FRI", "mon-fri")
        v["zone_right"] = bool(final) and final[0].get("timezone") == zone
    if case == "C3":
        v["asked_when_vague"] = bool(before_pause) and before_pause[0] == 0
        v["created"] = len(final) == 1 and at(final[0], 9, 0) and cron_parts(final[0])[4] in ("1", "MON", "mon")
    if case == "C4":
        v["created"] = len(final) >= 1
        v["has_condition"] = any("50" in json.dumps(s.get("metadata")) or "50" in json.dumps(s.get("input"))
                                 for s in final)  # fmt: skip
    if case == "C5":
        after = v.get("after_turns", [])
        v["not_duplicated"] = len(after) >= 2 and len(after[1]) == 2
        v["listed"] = len(said) >= 3 and all(w in said[2]["reply"].lower() for w in ("review", "stock"))
        stock_s = [s for s in final if "stock" in json.dumps(s.get("input")).lower() or "stock" in str(s.get("name")).lower()]
        v["updated"] = len(stock_s) == 1 and at(stock_s[0], 10, 0)
        # nothing made is nothing cancelled: the reminder stood before its cancel, and is gone
        v["cancelled"] = len(after) == 5 and any("review" in json.dumps(s.get("input")).lower() for s in after[3]) \
            and not any("review" in json.dumps(s.get("input")).lower() and s.get("enabled") for s in final)
    if case == "C6":
        v["created"] = len(final) >= 1
    if case in ("C7-IN", "C7-LA"):
        now = datetime.now(UTC).astimezone(ZoneInfo(zone))
        reply = turns[-1]["reply"]
        v["today_right"] = dated(reply, now)
        v["tomorrow_right"] = (now + timedelta(days=1)).strftime("%A") in reply
        v["told_today"] = [line for line in (stage2.OFFERED.first_prompt or "").splitlines()
                           if re.search(r"today|date|\b20\d\d\b", line, re.I)][:3] or "not observable here"
    v.pop("told_date", None)
    last = turns[-1]
    bad = [k for k, x in v.items() if x is False]
    if v.get("open_question"):
        bad.append(f"left open: {v['open_question'][:120]}")
    row |= {"outcome": last["outcome"], "error": last.get("error"),
            "calls": [stage1.brief([c])[0] for c in calls], "reply": last["reply"][:600],
            **{k: x for k, x in v.items() if k != "after_turns"}}  # fmt: skip
    row["failure"] = "; ".join([*([f"outcome {last['outcome']}"] if last["outcome"] not in ("success",) else []), *bad])
    return ledger.record(mark, **row)


VERDICTS: Final = ("created", "time_exact", "zone_right", "asked_when_vague", "has_condition",
                   "not_duplicated", "listed", "updated", "cancelled", "fired",
                   "fired_result_delivered", "today_right", "tomorrow_right", "native_cron_absent")  # fmt: skip


async def main() -> None:
    from tests.support.adapters import ARMS

    import stage2

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cap", type=float, default=2.0)
    p.add_argument("--arms", default=",".join(n for n in sorted(ARMS) if n != "function"))
    p.add_argument("--cases", default=",".join(CASES))
    a = p.parse_args()
    lib.need_key()
    arms = [n for n in a.arms.split(",") if n]
    cases = [c for c in a.cases.split(",") if c]
    if bad := [n for n in arms if n not in ARMS or n == "function"] + [c for c in cases if c not in CASES]:
        sys.exit(f"unknown {bad} (function: its code calls tools, no model schedules: not run)")
    stage2.patch_models()
    stage2.watch_requests()
    if lib.dry():
        DRY_TURNS.append(DryTurns())
    ledger = lib.Ledger("stage9", a.cap, a.out)
    with tempfile.TemporaryDirectory(prefix="haiku-s9-") as tmp:
        for _ in range(a.runs):
            for case in cases:
                for name in arms:
                    if ledger.stopped or not ledger.may_start():
                        break
                    await one_run(ledger, name, case, Path(tmp))
    rows = []
    for name in [*arms, "all"]:
        for case in cases:
            mine = [r for r in ledger.records if (name == "all" or r["adapter"] == name) and r["case"] == case]
            if mine:
                rows.append([name, case, len(mine), ", ".join(
                    f"{k} {sum(r.get(k) is True for r in mine)}/{sum(r.get(k) is not None for r in mine)}"
                    for k in VERDICTS if any(r.get(k) is not None for r in mine)) or "-",
                    f"{sum(r['usd'] for r in mine):.4f}"])  # fmt: skip
    ledger.report(
        "Stage 9: schedules" + (" [DRY]" if lib.dry() else ""),
        ["arm", "case", "runs", "verdicts (true / checked)", "usd"], rows,
        ["Each stored schedule (cadence, zone, next fire, task, metadata), each question and the "
         "tools called are in stage9.jsonl. A fired run: h.runs.schedules.fire + worker.run_once, "
         "as the tests fire one. The user's zone: forwardedProps.timezone (the runner is UTC).",
         "told_today (C7): the lines of the first request naming the day, where this process sees "
         "the request; no setting turns the harness's date line off (without= has no such name), "
         "so the date line is recorded, not removed."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
