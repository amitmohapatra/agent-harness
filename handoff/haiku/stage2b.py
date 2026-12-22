"""Stage 2b: results on against ``without={"results"}`` on a very big JSON tool result.

On main (479646ce: it holds ``without={"results"}``), every arm of stage 2 (the test suite's
eleven, built as stage 2 builds them). One deterministic harness tool, ``orders_document``,
returns one nested JSON document: orders, each with a nested customer (and address), a list of
line items and a status, generated from a fixed seed in two sizes (1,200 orders, about 0.5 MB;
4,800 orders, about 2 MB). Four questions a size, each with an exact answer computed here:
a lookup deep in the document, a count with a filter, a sum over nested line items of one group,
a top 3 by a computed value. Each question is run with results on and off, 2 runs each.

Order: run by run, question by question, size by size, arm by arm, on then off: a cap reached
part way leaves whole on/off pairs. The 4 USD cap estimates a run by the dearest of its kind
(size and results) so far; a kind not seen yet by its result read whole twice on the long card
(the whole document as input tokens at 3.5 characters a token, $0.50 a million), on or off.
No winner is declared: the table gives the numbers side by side.

    python handoff/haiku/stage2b.py --out build/haiku [--runs 2] [--cap 4] [--arms a,b]
        [--sizes medium,small,large] [--questions lookup,count,sum,top3,report]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import re
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import stage2  # noqa: E402

SEED: Final = 20261221
SIZES: Final = {"medium": 700, "small": 1_200, "large": 4_800}  # about 0.3, 0.5 and 2 MB
REGIONS: Final = ("north", "south", "east", "west", "central")
TIERS: Final = ("bronze", "silver", "gold", "platinum")
STATUSES: Final = ("shipped", "pending", "cancelled", "returned", "delivered")
CITIES: Final = ("Lyon", "Porto", "Oslo", "Graz", "Turin", "Ghent", "Cork", "Brno")
TOOL: Final = "orders_document"
SYSTEM: Final = "You answer questions about the company's orders with the tools you have."
OVERFLOW: Final = re.compile(
    r"prompt is too long|context (length|window)|too many tokens|maximum context|"
    r"exceeds the (available )?context|input is too long|context_length",
    re.I,
)
TRUNCATED: Final = re.compile(r"max_tokens|output limit|cut off|truncat", re.I)
#: the fifth kind, ``report``: an HTML file built from the document (served, its file fetched)
REPORT_ASK: Final = (
    "Build an HTML sales report from the orders: total revenue per region and the three largest "
    "orders. Give it to me as a file."
)
#: how a model got its numbers: the harness's readers, a shell or code, else the raw JSON read
READERS_USED: Final = frozenset({"query_result", "read_file", "Read", "ReadFile"})
CODE_USED: Final = frozenset({"execute", "sandbox_exec", "Bash", "Shell", "exec_command",
                              "shell", "code_interpreter"})  # fmt: skip


def document(n: int) -> dict[str, Any]:
    g = random.Random(SEED)
    orders = []
    for i in range(n):
        cid = g.randrange(1, n // 3 + 2)
        items = [
            {"sku": f"SKU-{g.randrange(1, 400):04d}", "qty": g.randrange(1, 9),
             "unit_price": g.randrange(3, 500)}
            for _ in range(g.randrange(1, 7))
        ]  # fmt: skip
        orders.append({
            "id": f"ORD-{i + 1:06d}", "status": g.choice(STATUSES),
            "placed": f"2026-{g.randrange(1, 13):02d}-{g.randrange(1, 29):02d}",
            "customer": {
                "id": f"C-{cid:05d}", "email": f"c{cid:05d}@example.com",
                "region": g.choice(REGIONS), "tier": g.choice(TIERS),
                "address": {"city": g.choice(CITIES), "zip": f"{g.randrange(10000, 99999)}"},
            },
            "items": items,
            "notes": g.choice(["", "gift", "fragile", "leave at door", "call first"]),
        })  # fmt: skip
    return {"generated": "2026-12-21", "currency": "USD", "orders": orders}


def total(order: dict[str, Any]) -> int:
    return sum(i["qty"] * i["unit_price"] for i in order["items"])


def numbers_in(answer: str) -> str:
    return answer.replace(",", "").replace("\u202f", "").replace("\u00a0", "")


def has_number(answer: str, value: int) -> bool:
    return re.search(rf"(?<![\d.]){value}(?:\.0+)?(?!\d)", numbers_in(answer)) is not None


def questions(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The four questions on ``doc``, each with its exact answer and its check."""
    orders = doc["orders"]
    deep = orders[int(len(orders) * 0.87)]
    count = sum(1 for o in orders if o["status"] == "returned" and o["customer"]["region"] == "west")
    group = sum(total(o) for o in orders
                if o["customer"]["tier"] == "gold" and o["status"] == "delivered")  # fmt: skip
    ranked = sorted(orders, key=total, reverse=True)
    assert len({total(o) for o in ranked[:4]}) == 4, "the top 3 must be unambiguous"
    top = [o["id"] for o in ranked[:3]]

    def in_order(answer: str) -> bool:
        at = [answer.find(i) for i in top]
        return all(x >= 0 for x in at) and at == sorted(at)

    return {
        "lookup": {
            "ask": f"What is the ZIP code of the delivery address of order {deep['id']}?",
            "expected": deep["customer"]["address"]["zip"],
            "check": lambda a, z=deep["customer"]["address"]["zip"]: z in a,
        },
        "count": {
            "ask": "How many orders have the status 'returned' and a customer in the 'west' "
            "region? Give the exact number.",
            "expected": count,
            "check": lambda a: has_number(a, count),
        },
        "sum": {
            "ask": "What is the total value (quantity times unit price, summed over every line "
            "item) of the orders whose customer tier is 'gold' and whose status is 'delivered'? "
            "Give the exact number.",
            "expected": group,
            "check": lambda a: has_number(a, group),
        },
        "report": {
            "ask": REPORT_ASK,
            "expected": report_truth(doc),
            "check": None,  # the delivered file's numbers: report_numbers
        },
        "top3": {
            "ask": "Which three orders have the largest order total (quantity times unit price "
            "summed over the order's line items)? Give their ids, largest first.",
            "expected": top,
            "check": in_order,
        },
    }


#: The readings of "revenue" the request leaves open (it names no status), each a set of order
#: statuses left out; a report is right when it follows one of them throughout. Each was seen in
#: the first full run's reports (stage 2b, small and large: net of cancelled and returned the
#: most often, then all orders, then net of cancelled alone).
READINGS: Final[dict[str, tuple[str, ...]]] = {
    "all orders": (),
    "without cancelled": ("cancelled",),
    "without cancelled or returned": ("cancelled", "returned"),
    "delivered or shipped only": ("cancelled", "returned", "pending"),
}


def report_truth(doc: dict[str, Any]) -> dict[str, Any]:
    """For each reading (:data:`READINGS`): revenue per region and the three largest orders by
    their totals among the orders it counts. ``regions``/``top3``: the first reading's (every
    order), kept for the plain tables."""
    orders = doc["orders"]
    readings = {}
    for name, left_out in READINGS.items():
        counted = [o for o in orders if o["status"] not in left_out]
        ranked = sorted(counted, key=total, reverse=True)
        readings[name] = {
            "regions": {r: sum(total(o) for o in counted if o["customer"]["region"] == r)
                        for r in REGIONS},
            "top3": [[o["id"], total(o)] for o in ranked[:3]],
        }  # fmt: skip
    first = readings["all orders"]
    return {"regions": first["regions"], "top3": first["top3"], "readings": readings}


def report_numbers(html: str, truth: dict[str, Any]) -> dict[str, Any]:
    """Which exact figures the HTML's text holds (tags dropped; thousands separators and a
    ``.00`` allowed), under each reading: each region's total, and each of the three largest
    orders' id with its total. Right when every region follows one reading and the three
    largest orders follow one (the request leaves both open; which ones is recorded)."""
    import html as markup

    text = markup.unescape(re.sub(r"<[^>]+>", " ", html))
    regions, top = {}, {}
    for name, want in truth["readings"].items():
        regions[name] = sum(1 for v in want["regions"].values() if has_number(text, v))
        top[name] = sum(1 for i, v in want["top3"] if i in text and has_number(text, v))
    whole = len(truth["regions"])
    regions_reading = next((n for n, k in regions.items() if k == whole), None)
    top3_reading = next((n for n, k in top.items() if k == 3), None)
    return {"regions_correct": max(regions.values()), "regions_of": whole,
            "regions_by_reading": regions, "top3_by_reading": top,
            "regions_reading": regions_reading, "top3_reading": top3_reading,
            "top3_correct": max(top.values()),
            "numbers_correct": regions_reading is not None and top3_reading is not None}  # fmt: skip


def how_got(calls: list[dict[str, Any]]) -> str:
    """How the model got its numbers, from its calls; a call that names the .html file is the
    file's writing, not a computation, and is left out."""
    plain = {c["tool"].split("__")[-1] for c in calls if ".html" not in c["args"]}
    ways = [w for w, names in (("readers", READERS_USED), ("shell or code", CODE_USED))
            if plain & names]  # fmt: skip
    return " + ".join(ways) or ("raw JSON only" if TOOL in plain else "no tool")


def dry_report_html(truth: dict[str, Any]) -> str:
    rows = "".join(f"<tr><td>{r}</td><td>{v:,}</td></tr>" for r, v in truth["regions"].items())
    top = "".join(f"<tr><td>{i}</td><td>{v:,}.00</td></tr>" for i, v in truth["top3"])
    return f"<!doctype html><html><body><table>{rows}</table><table>{top}</table></body></html>"


async def one_report_run(
    ledger: lib.Ledger, name: str, results: str, size: str, text: str,
    truth: dict[str, Any], tmp: Path,
) -> dict[str, Any]:  # fmt: skip
    """The ``report`` kind: served with ``serve_chat`` and a file store (as stage 1b), the
    delivered .html file fetched and its numbers checked against the truth."""
    import httpx
    from fastapi import FastAPI

    import stage1
    import stage1b
    from tests.support.adapters import options_of
    from tests.support.arm import arm
    from trellis import Harness, Settings
    from trellis.harness.agui.sse import decode

    mark = ledger.mark()
    row: dict[str, Any] = {"case": f"json-{size}-report", "adapter": name, "variant": "main",
                           "results": results, "size": size, "chars": len(text),
                           "question": "report", "expected": truth}  # fmt: skip
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    h = Harness(config=Settings(files_url=(work / "files").as_uri()))
    page = dry_report_html(truth)
    stage2.OFFERED = stage2.Offered()
    try:
        target, tools = await stage2.build(
            name, h, [doc_tool(text)], work, tool=TOOL, answer="The report is ready.",
            system=SYSTEM, plan=[(TOOL, {}), *stage1b.write_plan(name, page)],
            claude_script=stage1b.claude_script(page, [{"tool": TOOL, "args": {}}]),
        )  # fmt: skip
        # off: per agent (a chat request names no without): the agent's every run is without
        off = lib.results_mode(results)
        agent = arm(h.wrap(target, id=f"haiku-s2b-report-{name}",
                           framework_options=options_of(target), **off), tools)  # fmt: skip
        app = FastAPI()
        agent.serve_chat(app, identity=lambda request: "owner")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", timeout=900
        ) as client:
            body = {"threadId": f"t-{uuid.uuid4().hex[:8]}",
                    "messages": [{"id": "m1", "role": "user", "content": REPORT_ASK}]}
            response = await client.post("/agui/run", json=body)  # fmt: skip
            events = [e for _, e in decode(response.text)]
            last = events[-1] if events else {}
            finished = last.get("type") == "RUN_FINISHED"
            calls = stage1.calls_of(events)
            reply = stage1.reply_of(events)
            announced = [e["value"] for e in events if e.get("name") == "file"]
            html = [f for f in announced if str(f.get("file", "")).lower().endswith(".html")]
            row |= {
                "outcome": lib.outcome_of(last) if finished else "error",
                # the run's last event as it came, where it did not succeed: why it ended so
                "error": None if lib.outcome_of(last) == "success"
                else json.dumps(last, default=str)[:600],
                "tools_called": [c["tool"] for c in calls],
                "calls": stage1.brief(calls),
                **stage2.first_request(),
                "how": how_got(calls),
                "writers": "none by design (a function's model has no tools)"
                if name == "function" else
                [{"tool": c["tool"], "args": c["args"][:300]} for c in calls if ".html" in c["args"]],
                "html_file": html[0].get("file") if html else None,
                "answer": reply[:400],
            }  # fmt: skip
            if html:
                got = await client.get(html[0]["url"])
                ok, found = stage1.self_contained(got.text)
                row |= {
                    "delivered": got.status_code == 200
                    and got.headers.get("content-type", "").startswith("text/html"),
                    "self_contained": ok,
                    "external_refs": found,
                    **report_numbers(got.text, truth),
                }
            else:
                row |= {"delivered": False, "self_contained": None, "numbers_correct": None}
    except Exception as exc:  # a run that fails is recorded, never skipped
        row |= {"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                "delivered": False}  # fmt: skip
    finally:
        with contextlib.suppress(Exception):
            await h.aclose()
    said = f"{row.get('error') or ''}"
    row["kind"] = (
        "context overflow" if OVERFLOW.search(said) else
        "truncated" if TRUNCATED.search(said) else
        "turn limit (partial)" if row.get("outcome") == "partial" else
        "error" if row.get("outcome") != "success" else
        "no file" if not row["delivered"] else
        "wrong numbers" if not row.get("numbers_correct") else "success"
    )  # fmt: skip
    row["correct"] = row["kind"] == "success"
    row["failure"] = "" if row["correct"] else row["kind"]
    return ledger.record(mark, **row)


def kind_of(row: dict[str, Any]) -> str:
    """success / context overflow / truncated / error, from the run's status and its error."""
    said = f"{row.get('error') or ''}"
    if row.get("outcome") == "success" and (row.get("answer") or "").strip():
        return "success"
    if OVERFLOW.search(said):
        return "context overflow"
    if row.get("outcome") == "partial":  # cut by its budget: the framework's turn limit
        return "turn limit (partial)"
    if TRUNCATED.search(said) or row.get("outcome") == "success":
        return "truncated"
    return "error"


def doc_tool(text: str) -> Any:
    from trellis import tool

    @tool(side_effects="read")
    def orders_document() -> str:
        """Every order of the year as one JSON document: each order's id, status, date, customer
        (id, email, region, tier, address) and line items (sku, qty, unit_price), and notes."""
        return text

    return orders_document


async def one_run(
    ledger: lib.Ledger, name: str, results: str, size: str, text: str, q: str,
    question: dict[str, Any], tmp: Path,
) -> dict[str, Any]:  # fmt: skip
    from tests.support.adapters import options_of
    from tests.support.arm import arm
    from trellis import Harness, Hooks, Settings

    called: list[str] = []

    class Called(Hooks):
        async def before_tool(self, call: Any) -> None:
            called.append(call.tool)

    mark = ledger.mark()
    row: dict[str, Any] = {"case": f"json-{size}-{q}", "adapter": name, "variant": "main",
                           "results": results, "size": size, "chars": len(text), "question": q,
                           "expected": question["expected"]}  # fmt: skip
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    h = Harness(config=Settings(files_url=(work / "files").as_uri()))
    said = f"The answer: {question['expected']}." if q != "top3" else (
        "Largest first: " + ", ".join(question["expected"]) + ".")  # fmt: skip
    try:
        target, tools = await stage2.build(name, h, [doc_tool(text)], work, tool=TOOL,
                                           answer=said, system=SYSTEM)  # fmt: skip
        wrapped = h.wrap(target, id=f"haiku-s2b-{name}", framework_options=options_of(target),
                         hooks=[Called()])  # fmt: skip
        done = await asyncio.wait_for(
            arm(wrapped, tools).run(
                question["ask"], user="owner", thread=f"t-{uuid.uuid4().hex[:8]}",
                **lib.results_mode(results),
            ),
            timeout=900,
        )  # fmt: skip
        answer = str(done.answer or "")
        row |= {
            "outcome": str(getattr(done.status, "value", done.status)).lower(),
            "error": str(done.error)[:400] if done.error else None,
            "answer": answer[:400],
            "correct": bool(question["check"](answer)),
            "tools_called": called,
        }
    except Exception as exc:  # a run that fails is recorded, never skipped
        row |= {"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                "correct": False, "tools_called": called}  # fmt: skip
    finally:
        with contextlib.suppress(Exception):
            await h.aclose()
    row["kind"] = kind_of(row)
    row["failure"] = "" if row["correct"] else f"{row['kind']}; not the exact answer"
    return ledger.record(mark, **row)


def worst_case(chars: int) -> float:
    """A run of a kind not seen yet: the document read whole twice, on the long card."""
    return 2 * chars / 3.5 * 0.50 / 1_000_000


def mean(rows: list[dict[str, Any]], key: str) -> str:
    values = [float(r.get(key) or 0) for r in rows]
    return f"{statistics.mean(values):,.4g}" if values else "-"


def side(rows: list[dict[str, Any]]) -> list[str]:
    kinds: dict[str, int] = {}
    for r in rows:
        if r["kind"] != "success":
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    return [
        f"{sum(1 for r in rows if r['correct'])}/{len(rows)}" if rows else "-",
        mean(rows, "tokens_in"), mean(rows, "tokens_out"), mean(rows, "usd"),
        mean(rows, "seconds"), mean(rows, "model_calls"),
        ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) or "-",
    ]


async def main() -> None:
    from tests.support.adapters import ARMS

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-turns", type=int, default=stage2.TURNS,
                   help="the OpenAI arms' max_turns (0: the SDK's own, 10)")
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--cap", type=float, default=4.0)
    p.add_argument("--arms", default=",".join(sorted(ARMS)))
    p.add_argument("--sizes", default=",".join(SIZES))
    p.add_argument("--questions", default="lookup,count,sum,top3")
    a = p.parse_args()
    lib.need_key()
    docs = {s: json.dumps(document(SIZES[s])) for s in a.sizes.split(",")}
    assert 450_000 < len(docs.get("small", "x" * 500_000)) < 600_000
    assert 1_900_000 < len(docs.get("large", "x" * 2_000_000)) < 2_200_000
    asked = {s: questions(json.loads(d)) for s, d in docs.items()}
    stage2.patch_models()
    stage2.turn_limit(a.max_turns)
    stage2.watch_requests()
    window = None
    if not lib.dry():
        with contextlib.suppress(Exception):
            from trellis.harness.gateways import _limits_of

            window = _limits_of(lib.MODEL)
    ledger = lib.Ledger("stage2b", a.cap, a.out)
    arms = [n for n in a.arms.split(",") if n]
    dearest: dict[tuple[str, str], float] = {}
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="haiku-s2b-") as tmp:
        for _ in range(a.runs):
            for q in a.questions.split(","):
                for size, text in docs.items():
                    for name in arms:
                        for results in ("on", "off"):
                            kind = (size, results)
                            estimate = dearest.get(kind, worst_case(len(text)))
                            if ledger.stopped or not ledger.may_start(estimate):
                                break
                            if q == "report":
                                row = await one_report_run(ledger, name, results, size, text,
                                                           asked[size][q]["expected"], Path(tmp))  # fmt: skip
                            else:
                                row = await one_run(ledger, name, results, size, text, q,
                                                    asked[size][q], Path(tmp))  # fmt: skip
                            dearest[kind] = max(dearest.get(kind, 0.0), row["usd"])
    rows = []
    for name in [*arms, "all"]:
        for size in docs:
            mine = [r for r in ledger.records if r["question"] != "report"
                    and (name == "all" or r["adapter"] == name) and r["size"] == size]  # fmt: skip
            on = [r for r in mine if r["results"] == "on"]
            off = [r for r in mine if r["results"] == "off"]
            rows.append([name, size, *side(on), *side(off)])
    ledger.report(
        "Stage 2b: a very big JSON result, results on | off" + (" [DRY]" if lib.dry() else ""),
        ["arm", "size", "ON correct", "in tok", "out tok", "usd", "s", "model calls", "ON failures",
         "OFF correct", "in tok", "out tok", "usd", "s", "model calls", "OFF failures"],
        rows,
        ["Sizes: " + ", ".join(f"{k} {len(v)/1e6:.2f} MB ({SIZES[k]} orders)" for k, v in docs.items())
         + f"; seed {SEED}.",
         "Questions: lookup (a ZIP deep in the document), count (status and region filter), sum "
         "(line items of gold, delivered orders), top3 (largest order totals, in order). "
         "Exact answers are in stage2b.jsonl (expected).",
         f"The model's window as the route reports it (input, output): {window}. A run whose "
         "whole result cannot fit is run all the same: its failure is the finding.",
         "Means are per run; failures by kind: context overflow, truncated, error (raw error in "
         "stage2b.jsonl). No winner is declared.",
         f"Wall time of the stage: {time.monotonic() - began:.0f} s."],
    )  # fmt: skip
    reports = [r for r in ledger.records if r["question"] == "report"]
    if reports:
        report_table(ledger, reports, arms)
    ledger.details()


def report_table(ledger: lib.Ledger, reports: list[dict[str, Any]], arms: list[str]) -> None:
    def half(rows: list[dict[str, Any]]) -> list[str]:
        if not rows:
            return ["-"] * 8
        kinds: dict[str, int] = {}
        for r in rows:
            if r["kind"] != "success":
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        of = rows[0]["expected"]["regions"]
        return [
            lib.count(rows, "delivered"), lib.count(rows, "numbers_correct"),
            f"{sum(r.get('regions_correct', 0) for r in rows)}/{len(of) * len(rows)}",
            f"{sum(r.get('top3_correct', 0) for r in rows)}/{3 * len(rows)}",
            "; ".join(sorted({f"{r.get('regions_reading') or 'none'} / {r.get('top3_reading') or 'none'}"
                              for r in rows if r.get("delivered")})) or "-",
            ", ".join(sorted({r.get("how", "-") for r in rows})),
            ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) or "-",
            f"{sum(r['usd'] for r in rows):.4f}",
        ]

    rows = []
    for name in [*arms, "all"]:
        for size in sorted({r["size"] for r in reports}):
            mine = [r for r in reports if (name == "all" or r["adapter"] == name)
                    and r["size"] == size]  # fmt: skip
            rows.append([name, size,
                         *half([r for r in mine if r["results"] == "on"]),
                         *half([r for r in mine if r["results"] == "off"])])  # fmt: skip
    ledger.report(
        "Stage 2b report: an HTML sales report from the JSON, results on | off"
        + (" [DRY]" if lib.dry() else ""),
        ["arm", "size", "ON delivered", "all numbers", "regions", "top3", "reading", "how", "failures",
         "usd", "OFF delivered", "all numbers", "regions", "top3", "reading", "how", "failures", "usd"],
        rows,
        [f"Asked: \"{REPORT_ASK}\" Served with serve_chat and a file store; the delivered .html "
         "file fetched and its text checked for each region's exact revenue and the three "
         "largest orders' ids with their totals (thousands separators, .00 allowed). The request "
         "names no order status, so each reading counts: " + ", ".join(READINGS) + "; a report "
         "is right when all five regions follow one reading and the three orders one "
         "(regions/top3 per reading count the best one; 'reading' says which: regions / top3).",
         "how: readers (query_result, read_file, Read), shell or "
         "code, raw JSON only (the model read the document itself). function: its model has no "
         "tools, so it cannot deliver a file (by design). No winner is declared."],
    )  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main())
