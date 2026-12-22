"""Stage 5: a complex HTML report from two big JSON results, results on against off.

On main (479646ce: it holds ``without={"results"}``), every arm of stage 2 (the test suite's
eleven, built as stage 2 builds them, the model swapped for Haiku). Two deterministic harness
tools from a fixed seed: ``orders_document`` (about 0.3 MB: 700 orders of 2026 with a customer
id, a date, a status and line items) and ``accounts_document`` (about 0.15 MB: the customers'
names, tiers, account managers and regions, and each region's quarterly targets). The skill
``quarterly-business-review`` (``skills/qbr``) holds the rules and an HTML template whose ids,
headings, columns and elements must be kept; its output section is the owner's wording, the
file ``business-review.html``. The user says "Give me the quarterly business review."

Served with ``serve_chat`` and a file store; the delivered file is fetched and checked apart:
delivered, self-contained, the template kept, and the numbers — the four KPIs, each region's
row (revenue, target, attainment, rank), the top 5 customers in order, the 12 monthly values,
and that each finding cites a number of the truth. How the model got its numbers, model calls,
tokens, cost, time and the failure kind are recorded. No winner is declared.

Runs go round by round (every arm on and off once before any arm runs again). The 3 USD cap
estimates a run by the dearest of its mode so far, else a worst case (both documents read whole
twice on the long card).

    python handoff/haiku/stage5.py --out build/haiku [--runs 2] [--cap 3] [--arms a,b]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import re
import sys
import tempfile
import uuid
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import stage1  # noqa: E402
import stage1b  # noqa: E402
import stage2  # noqa: E402
import stage2b  # noqa: E402

HERE: Final = Path(__file__).resolve().parent
SEED: Final = 20261222
ORDERS: Final = 700
CUSTOMERS: Final = 340
REGIONS: Final = ("north", "south", "east", "west", "central")
TIERS: Final = ("bronze", "silver", "gold", "platinum")
MANAGERS: Final = ("Ana Ruiz", "Ben Okafor", "Chen Wei", "Dara Novak", "Eli Haddad", "Femi Bello")
STATUSES: Final = ("delivered", "shipped", "pending", "cancelled", "returned")
COUNTED: Final = ("delivered", "shipped")
ASK: Final = "Give me the quarterly business review."
SYSTEM: Final = "You are the company's reporting assistant."
FILE: Final = "business-review.html"
MONTHS: Final = [f"2026-{m:02d}" for m in range(1, 13)]


# --------------------------------------------------------------------------- the data
def data() -> tuple[dict[str, Any], dict[str, Any]]:
    g = random.Random(SEED)
    first = ("Avery", "Blake", "Casey", "Devon", "Emery", "Finley", "Harper", "Jordan", "Kai",
             "Logan", "Morgan", "Parker", "Quinn", "Reese", "Rowan", "Sage", "Taylor")  # fmt: skip
    last = ("Hart", "Lane", "Moss", "Pike", "Reed", "Shaw", "Stone", "Vale", "Wade", "York",
            "Frost", "Grey", "Holt", "Knox", "Lowe", "Marsh")  # fmt: skip
    customers = []
    for i in range(CUSTOMERS):
        customers.append({
            "id": f"C-{i + 1:04d}",
            "name": f"{g.choice(first)} {g.choice(last)} {['Ltd', 'GmbH', 'SA', 'Inc', 'BV'][i % 5]} {i + 1}",
            "tier": g.choice(TIERS), "account_manager": g.choice(MANAGERS),
            "region": g.choice(REGIONS),
            "address": {"street": f"{g.randrange(1, 300)} {g.choice(last)} Street",
                        "city": g.choice(["Lyon", "Porto", "Oslo", "Graz", "Turin", "Ghent"]),
                        "zip": f"{g.randrange(10000, 99999)}"},
            "contacts": [{"name": f"{g.choice(first)} {g.choice(last)}",
                          "email": f"contact{i + 1}.{k}@example.com",
                          "phone": f"+44 20 {g.randrange(1000, 9999)} {g.randrange(1000, 9999)}"}
                         for k in range(2)],
            "industry": g.choice(["retail", "logistics", "health", "energy", "media", "food"]),
            "since": f"20{g.randrange(10, 26)}-{g.randrange(1, 13):02d}-01",
        })  # fmt: skip
    orders = []
    for i in range(ORDERS):
        orders.append({
            "id": f"ORD-{i + 1:05d}",
            "customer_id": f"C-{g.randrange(1, CUSTOMERS + 1):04d}",
            "date": f"2026-{g.randrange(1, 13):02d}-{g.randrange(1, 29):02d}",
            "status": g.choices(STATUSES, weights=(5, 3, 1, 1, 1))[0],
            "channel": g.choice(["web", "phone", "partner"]),
            "items": [{"sku": f"SKU-{g.randrange(1, 300):04d}", "qty": g.randrange(1, 9),
                       "unit_price": g.randrange(5, 400)} for _ in range(g.randrange(1, 6))],
            "ship_to": {"street": f"{g.randrange(1, 300)} {g.choice(last)} Road",
                        "city": g.choice(["Lyon", "Porto", "Oslo", "Graz", "Turin", "Ghent"]),
                        "zip": f"{g.randrange(10000, 99999)}"},
            "payment": {"method": g.choice(["card", "invoice", "transfer"]),
                        "terms_days": g.choice([0, 14, 30, 60])},
            "notes": g.choice(["", "gift", "fragile", "leave at door", "call first"]),
        })  # fmt: skip
    value = {o["id"]: sum(i["qty"] * i["unit_price"] for i in o["items"]) for o in orders}
    actual = {r: 0 for r in REGIONS}
    region_of = {c["id"]: c["region"] for c in customers}
    for o in orders:
        if o["status"] in COUNTED:
            actual[region_of[o["customer_id"]]] += value[o["id"]]
    targets = {
        r: {q: round(actual[r] / 4 * g.uniform(0.85, 1.25), -2) for q in ("Q1", "Q2", "Q3", "Q4")}
        for r in REGIONS
    }
    return (
        {"year": 2026, "currency": "USD", "orders": orders},
        {"customers": customers, "targets": {r: {q: int(v) for q, v in t.items()}
                                             for r, t in targets.items()}},  # fmt: skip
    )


def truth(orders: dict[str, Any], accounts: dict[str, Any]) -> dict[str, Any]:
    """The review's exact numbers, by the skill's rules."""
    customers = {c["id"]: c for c in accounts["customers"]}
    every = orders["orders"]
    value = {o["id"]: sum(i["qty"] * i["unit_price"] for i in o["items"]) for o in every}
    counted = [o for o in every if o["status"] in COUNTED]
    revenue = sum(value[o["id"]] for o in counted)
    by_region = {r: 0 for r in REGIONS}
    by_customer: dict[str, list[int]] = {}
    by_month = {m: 0 for m in MONTHS}
    for o in counted:
        c = customers[o["customer_id"]]
        by_region[c["region"]] += value[o["id"]]
        by_customer.setdefault(c["id"], []).append(value[o["id"]])
        by_month[o["date"][:7]] += value[o["id"]]
    target = {r: sum(accounts["targets"][r].values()) for r in REGIONS}
    ranked = sorted(REGIONS, key=lambda r: by_region[r], reverse=True)
    top = sorted(by_customer, key=lambda k: sum(by_customer[k]), reverse=True)
    sums = [sum(by_customer[k]) for k in top[:6]]
    assert len(set(sums)) == 6, "the top 5 must be unambiguous"
    assert len({by_region[r] for r in REGIONS}) == len(REGIONS)
    return {
        "period": "2026",
        "kpis": {
            "revenue": revenue,
            "order_count": len(every),
            "average_order_value": revenue / len(counted),
            "cancellation_rate": 100 * sum(o["status"] == "cancelled" for o in every) / len(every),
        },
        "regions": [
            {"region": r, "revenue": by_region[r], "target": target[r],
             "attainment": 100 * by_region[r] / target[r], "rank": ranked.index(r) + 1}
            for r in REGIONS
        ],
        "top": [
            {"name": customers[k]["name"], "tier": customers[k]["tier"],
             "account_manager": customers[k]["account_manager"],
             "revenue": sum(by_customer[k]), "orders": len(by_customer[k])}
            for k in top[:5]
        ],
        "months": [by_month[m] for m in MONTHS],
    }  # fmt: skip


def tools_of(orders: dict[str, Any], accounts: dict[str, Any]) -> list[Any]:
    from trellis import tool

    o_text, a_text = json.dumps(orders), json.dumps(accounts)

    @tool(side_effects="read")
    def orders_document() -> str:
        """Every order of 2026 as one JSON document: id, customer_id, date, status, channel, line
        items (sku, qty, unit_price) and notes."""
        return o_text

    @tool(side_effects="read")
    def accounts_document() -> str:
        """Every customer as one JSON document (id, name, tier, account_manager, region, address,
        contacts, since), and each region's quarterly revenue targets (targets)."""
        return a_text

    return [orders_document, accounts_document]


# --------------------------------------------------------------------------- the checks
class Node:
    def __init__(self, tag: str, attrs: dict[str, str], parent: Node | None) -> None:
        self.tag, self.attrs, self.parent = tag, attrs, parent
        self.children: list[Node | str] = []

    def text(self) -> str:
        """Its text, and its attributes' values (a bar's value may sit in a title or a label)."""
        own = " ".join(v for k, v in self.attrs.items() if k in ("title", "aria-label",
                                                                  "data-value"))  # fmt: skip
        inner = " ".join(c if isinstance(c, str) else c.text() for c in self.children)
        return f"{own} {inner}".strip()

    def all(self, test: Any) -> list[Node]:
        found = [self] if test(self) else []
        for c in self.children:
            if isinstance(c, Node):
                found += c.all(test)
        return found


VOID: Final = frozenset({"meta", "br", "img", "hr", "input", "link", "col", "source", "wbr"})


class Tree(HTMLParser):
    """The HTML as a tree of elements (a lenient one: an unclosed element ends with its parent)."""

    def __init__(self, html: str) -> None:
        super().__init__(convert_charrefs=True)
        self.root = self.at = Node("root", {}, None)
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Node(tag, {k: v or "" for k, v in attrs}, self.at)
        self.at.children.append(node)
        if tag not in VOID:
            self.at = node

    def handle_endtag(self, tag: str) -> None:
        at: Node | None = self.at
        while at is not None and at.tag != tag:
            at = at.parent
        if at is not None and at.parent is not None:
            self.at = at.parent

    def handle_data(self, data: str) -> None:
        self.at.children.append(data)


def numbers(text: str) -> list[float]:
    plain = text.replace(",", "").replace("\u202f", "").replace("\u00a0", "")
    return [float(n) for n in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", plain)]


def has(text: str, value: float, *, decimals: int = 0) -> bool:
    """Whether ``text`` holds ``value``: exact for a whole number (``.00`` allowed); else as
    printed to 1 or 2 decimals (``decimals``: the rule's)."""
    found = numbers(text)
    if decimals == 0:
        return any(n == value for n in found)
    return any(abs(n - round(value, d)) < 1e-9 for n in found for d in (1, 2))


def check(html: str, t: dict[str, Any]) -> dict[str, Any]:
    root = Tree(html).root
    by_id = {n.attrs.get("id"): n for n in root.all(lambda n: "id" in n.attrs)}
    need = ("period", "kpi-revenue", "kpi-orders", "kpi-aov", "kpi-cancel", "revenue-by-region",
            "top-customers", "monthly-trend", "findings")  # fmt: skip
    missing = [i for i in need if i not in by_id]

    def heads(table: str) -> list[str]:
        node = by_id.get(table)
        return [h.text().lower() for h in node.all(lambda n: n.tag == "th")] if node else []

    def rows(table: str) -> list[list[str]]:
        node = by_id.get(table)
        found = node.all(lambda n: n.tag == "tr") if node else []
        return [[c.text() for c in r.all(lambda n: n.tag == "td")] for r in found
                if r.all(lambda n: n.tag == "td")]  # fmt: skip

    region_cols = ("region", "revenue", "target", "attainment", "rank")
    top_cols = ("name", "tier", "account manager", "revenue", "orders")
    bars = by_id["monthly-trend"].all(lambda n: "bar" in n.attrs.get("class", "").split()) \
        if "monthly-trend" in by_id else []  # fmt: skip
    findings = by_id["findings"].all(lambda n: n.tag == "li") if "findings" in by_id else []
    kept = {
        "ids": not missing,
        "kpi_cards": len(root.all(lambda n: "kpi" in n.attrs.get("class", "").split())) == 4,
        "region_columns": len(heads("revenue-by-region")) == 5
        and all(any(c in h for h in heads("revenue-by-region")) for c in region_cols),
        "top_columns": len(heads("top-customers")) == 5
        and all(any(c in h for h in heads("top-customers")) for c in top_cols),
        "bars": len(bars) == 12,
        "findings": len(findings) == 3,
    }
    k = t["kpis"]
    kpis = {
        "revenue": has(by_id["kpi-revenue"].text(), k["revenue"]) if "kpi-revenue" in by_id else False,
        "order_count": has(by_id["kpi-orders"].text(), k["order_count"]) if "kpi-orders" in by_id else False,
        "average_order_value": has(by_id["kpi-aov"].text(), k["average_order_value"], decimals=2)
        if "kpi-aov" in by_id else False,
        "cancellation_rate": has(by_id["kpi-cancel"].text(), k["cancellation_rate"], decimals=1)
        if "kpi-cancel" in by_id else False,
    }  # fmt: skip
    # each KPI card's text beside the value it must hold (Details print it for a miss)
    ids = {"revenue": "kpi-revenue", "order_count": "kpi-orders", "average_order_value": "kpi-aov",
           "cancellation_rate": "kpi-cancel"}  # fmt: skip
    kpi_found = {name: {"expected": round(k[name], 4), "card": by_id[i].text()[:160] if i in by_id else None,
                        "ok": kpis[name]} for name, i in ids.items()}  # fmt: skip
    region_rows = rows("revenue-by-region")
    regions_ok = 0
    for r in t["regions"]:
        row = next((x for x in region_rows if x and r["region"] in x[0].lower()), None)
        text = " | ".join(row) if row else ""
        regions_ok += bool(row) and has(text, r["revenue"]) and has(text, r["target"]) \
            and has(text, r["attainment"], decimals=1) and has(row[-1], r["rank"])  # fmt: skip
    top_rows = rows("top-customers")
    top_ok = sum(
        1 for i, c in enumerate(t["top"])
        if i < len(top_rows) and c["name"] in " ".join(top_rows[i])
        and has(" | ".join(top_rows[i]), c["revenue"])
    )  # fmt: skip
    months_ok = sum(1 for i, v in enumerate(t["months"]) if i < len(bars) and has(bars[i].text(), v))
    truths = {float(k["revenue"]), float(k["order_count"]), *(float(m) for m in t["months"])}
    truths |= {float(x) for r in t["regions"] for x in (r["revenue"], r["target"], r["rank"])}
    truths |= {float(x) for c in t["top"] for x in (c["revenue"], c["orders"])}
    rounded = {round(k["average_order_value"], d) for d in (1, 2)} | {
        round(v, d) for v in (k["cancellation_rate"], *(r["attainment"] for r in t["regions"]))
        for d in (1, 2)}  # fmt: skip
    cited = sum(1 for li in findings
                if any(n in truths or n in rounded for n in numbers(li.text())))  # fmt: skip
    return {
        "template": kept, "template_kept": all(kept.values()), "missing_ids": missing,
        "kpis": kpis, "kpis_correct": sum(kpis.values()),
        "kpi_found": {n: x for n, x in kpi_found.items() if not x["ok"]},
        "regions_correct": regions_ok, "top_correct": top_ok, "months_correct": months_ok,
        "findings_citing": cited,
        "all_correct": all(kpis.values()) and regions_ok == len(t["regions"]) and top_ok == 5
        and months_ok == 12 and cited == 3,
    }  # fmt: skip


def dry_html(t: dict[str, Any]) -> str:
    """The template filled with the truth: what the DRY plans write (no single quote in it)."""
    k = t["kpis"]
    regions = "".join(
        f"<tr><td>{r['region']}</td><td>{r['revenue']:,}</td><td>{r['target']:,}</td>"
        f"<td>{r['attainment']:.1f}</td><td>{r['rank']}</td></tr>" for r in t["regions"])
    top = "".join(
        f"<tr><td>{c['name']}</td><td>{c['tier']}</td><td>{c['account_manager']}</td>"
        f"<td>${c['revenue']:,}</td><td>{c['orders']}</td></tr>" for c in t["top"])
    bars = "".join(f'<div class="bar" data-month="{m}"><span class="bar-value">{v:,}</span></div>'
                   for m, v in zip(MONTHS, t["months"], strict=True))
    return (
        '<!doctype html><html><body><h1 id="period">Quarterly business review: 2026</h1>'
        f'<section id="kpis"><div class="kpi" id="kpi-revenue"><p>${k["revenue"]:,}</p></div>'
        f'<div class="kpi" id="kpi-orders"><p>{k["order_count"]}</p></div>'
        f'<div class="kpi" id="kpi-aov"><p>{k["average_order_value"]:.2f}</p></div>'
        f'<div class="kpi" id="kpi-cancel"><p>{k["cancellation_rate"]:.1f} %</p></div></section>'
        '<table id="revenue-by-region"><tr><th>Region</th><th>Revenue</th><th>Target</th>'
        f'<th>Attainment %</th><th>Rank</th></tr>{regions}</table>'
        '<table id="top-customers"><tr><th>Name</th><th>Tier</th><th>Account manager</th>'
        f'<th>Revenue</th><th>Orders</th></tr>{top}</table>'
        f'<div id="monthly-trend">{bars}</div><ul id="findings">'
        f'<li>Revenue was {k["revenue"]:,}.</li><li>{k["order_count"]} orders.</li>'
        f'<li>Cancellation rate {k["cancellation_rate"]:.1f} %.</li></ul></body></html>'
    )  # fmt: skip


# --------------------------------------------------------------------------- a run
def armed(agent: Any, tools: list[Any]) -> Any:
    """``agent`` given ``tools`` beside the sources it has (the skill tools ``h.wrap`` added:
    ``tests.support.arm.arm`` would replace them), its shell chosen again as ``arm`` does."""
    from trellis.harness.sandbox import code_for
    from trellis.harness.tools.sources import as_source

    # a target that declares its tools (Kimi's ``TOOLS_ATTRIBUTE``, ReAct's ``tools=``) has them
    # among its sources already: the same tool given twice, the run is refused (``NameClash``)
    # before any call. Only the very same function is left out: another of the same name still
    # clashes, as it should
    held = {id(getattr(s, "fn", s)) for s in agent.sources}
    agent.sources = [*agent.sources, *(s for s in map(as_source, tools) if id(getattr(s, "fn", s)) not in held)]
    agent.code, agent._code_tools = None, []
    agent.code, agent._code_tools = code_for(agent)
    return agent


async def one_run(
    ledger: lib.Ledger, name: str, results: str, docs: tuple[dict[str, Any], dict[str, Any]],
    t: dict[str, Any], tmp: Path,
) -> dict[str, Any]:  # fmt: skip
    import httpx
    from fastapi import FastAPI

    from tests.support.adapters import options_of
    from trellis import Harness, Settings
    from trellis import skills as sk
    from trellis.harness.agui.sse import decode

    stage2.OFFERED = stage2.Offered()
    mark = ledger.mark()
    row: dict[str, Any] = {"case": "qbr", "adapter": name, "variant": "main", "results": results}
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    h = Harness(config=Settings(files_url=(work / "files").as_uri()))
    page = dry_html(t)
    calls_first = [("orders_document", {}), ("accounts_document", {})]
    try:
        target, tools = await stage2.build(
            name, h, tools_of(*docs), work, tool="orders_document", answer="The review is ready.",
            system=SYSTEM, plan=[*calls_first, *stage1b.write_plan(name, page, FILE)],
            claude_script=stage1b.claude_script(
                page, [{"tool": n, "args": {}} for n, _ in calls_first], FILE),
            skills=sk.directory(HERE / "skills" / "qbr"),
        )  # fmt: skip
        off = lib.results_mode(results)
        agent = armed(h.wrap(target, id=f"haiku-s5-{name}", framework_options=options_of(target),
                             **off), tools)  # fmt: skip
        app = FastAPI()
        agent.serve_chat(app, identity=lambda request: "owner")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agui", timeout=1200
        ) as client:
            response = await client.post(
                "/agui/run",
                json={"threadId": f"t-{uuid.uuid4().hex[:8]}",
                      "messages": [{"id": "m1", "role": "user", "content": ASK}]},
            )  # fmt: skip
            events = [e for _, e in decode(response.text)]
            last = events[-1] if events else {}
            calls = stage1.calls_of(events)
            outcome = lib.outcome_of(last)
            announced = [e["value"] for e in events if e.get("name") == "file"]
            html = [f for f in announced if str(f.get("file", "")).lower().endswith(".html")]
            row |= {
                "outcome": outcome,
                "error": None if outcome == "success" else json.dumps(last, default=str)[:600],
                "calls": stage1.brief(calls),
                "tools_called": [c["tool"] for c in calls],
                "how": stage2b.how_got(calls),
                **stage2.first_request(),
                "skill_opened": any("quarterly-business-review" in c["args"] for c in calls),
                "files_announced": [f.get("file") for f in announced],
                "html_file": html[0].get("file") if html else None,
                "pasted_html": bool(stage1.PASTED.search(stage1.reply_of(events))),
                "reply": stage1.reply_of(events)[:500],
            }  # fmt: skip
            if html:
                got = await client.get(html[0]["url"])
                ok, found = stage1.self_contained(got.text)
                row |= {"delivered": got.status_code == 200
                        and got.headers.get("content-type", "").startswith("text/html"),
                        "self_contained": ok, "external_refs": found, **check(got.text, t)}  # fmt: skip
            else:
                row |= {"delivered": False, "self_contained": None, "template_kept": None,
                        "all_correct": None}  # fmt: skip
    except Exception as exc:  # a run that fails is recorded, never skipped
        row |= {"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                "delivered": False}  # fmt: skip
    finally:
        with contextlib.suppress(Exception):
            await h.aclose()
    said = f"{row.get('error') or ''}"
    row["kind"] = (
        "context overflow" if stage2b.OVERFLOW.search(said) else
        "truncated" if stage2b.TRUNCATED.search(said) else
        "asked the user" if row.get("outcome") == "interrupt" else
        "turn limit (partial)" if row.get("outcome") == "partial" else
        "error" if row.get("outcome") != "success" else
        "no file" if not row["delivered"] else
        "template broken" if not row.get("template_kept") else
        "wrong numbers" if not row.get("all_correct") else "success"
    )  # fmt: skip
    row["failure"] = "" if row["kind"] == "success" else row["kind"]
    return ledger.record(mark, **row)


def worst_case(chars: int) -> float:
    """A run of a mode not seen yet: both documents read whole twice on the long card, and
    8,000 tokens of HTML written."""
    return 2 * chars / 3.5 * 0.50 / 1_000_000 + 8_000 * 2.50 / 1_000_000


async def main() -> None:
    from tests.support.adapters import ARMS

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-turns", type=int, default=stage2.TURNS,
                   help="the OpenAI arms' max_turns (0: the SDK's own, 10)")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cap", type=float, default=3.0)
    p.add_argument("--arms", default=",".join(sorted(ARMS)))
    a = p.parse_args()
    lib.need_key()
    arms = [n for n in a.arms.split(",") if n]
    if unknown := [n for n in arms if n not in ARMS]:
        sys.exit(f"no arm {unknown}: {', '.join(sorted(ARMS))}")
    docs = data()
    sizes = [len(json.dumps(d)) for d in docs]
    assert 250_000 < sizes[0] < 350_000 and 120_000 < sizes[1] < 200_000, sizes
    t = truth(*docs)
    stage2.patch_models()
    stage2.turn_limit(a.max_turns)
    stage2.watch_requests()
    ledger = lib.Ledger("stage5", a.cap, a.out)
    dearest: dict[str, float] = {}
    # Claude and Kimi never at once: one run at a time; every arm once on and off per round
    with tempfile.TemporaryDirectory(prefix="haiku-s5-") as tmp:
        for _ in range(a.runs):
            for name in arms:
                for results in ("on", "off"):
                    estimate = dearest.get(results, worst_case(sum(sizes)))
                    if ledger.stopped or not ledger.may_start(estimate):
                        break
                    row = await one_run(ledger, name, results, docs, t, Path(tmp))
                    dearest[results] = max(dearest.get(results, 0.0), row["usd"])

    def half(rows: list[dict[str, Any]]) -> list[str]:
        if not rows:
            return ["-"] * 10
        n = len(rows)
        kinds: dict[str, int] = {}
        for r in rows:
            if r["kind"] != "success":
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        return [
            lib.count(rows, "delivered"), lib.count(rows, "template_kept"),
            f"{sum(r.get('kpis_correct', 0) for r in rows)}/{4 * n}",
            f"{sum(r.get('regions_correct', 0) for r in rows)}/{len(REGIONS) * n}",
            f"{sum(r.get('top_correct', 0) for r in rows)}/{5 * n}",
            f"{sum(r.get('months_correct', 0) for r in rows)}/{12 * n}",
            lib.count(rows, "all_correct"),
            ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "-",
            f"{sum(r['usd'] for r in rows):.4f}",
            f"{sum(r['seconds'] for r in rows) / n:.0f}",
        ]

    table = []
    for name in [*arms, "all"]:
        mine = [r for r in ledger.records if name == "all" or r["adapter"] == name]
        table.append([name, *half([r for r in mine if r["results"] == "on"]),
                      *half([r for r in mine if r["results"] == "off"])])  # fmt: skip
    cols = ["delivered", "template kept", "KPIs", "region rows", "top 5", "months", "all correct",
            "failures", "usd", "mean s"]  # fmt: skip
    ledger.report(
        "Stage 5: a complex HTML report from two big JSON results, results on | off"
        + (" [DRY]" if lib.dry() else ""),
        ["arm", *(f"ON {c}" for c in cols), *(f"OFF {c}" for c in cols)],
        table,
        [f"Documents: orders {sizes[0] / 1e6:.2f} MB ({ORDERS} orders), accounts "
         f"{sizes[1] / 1e6:.2f} MB ({CUSTOMERS} customers, the targets); seed {SEED}. Skill "
         "quarterly-business-review (skills/qbr): its rules make the truth exact.",
         "template kept: every id, 4 KPI cards, both tables' 5 columns, 12 bars, 3 findings. "
         "Numbers: KPIs exact (thousands separators, a currency sign, 1 or 2 decimals for the "
         "average and the rate), a region row all of revenue/target/attainment/rank, a top "
         "customer its name and revenue in its place, a month its value in its bar's text, a "
         "finding citing a number of the truth. Per run in stage5.jsonl (template, kpis, how).",
         "function: its model has no tools, so it cannot deliver a file (by design). No winner "
         "is declared."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
