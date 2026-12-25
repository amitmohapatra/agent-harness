"""The free-conversation set: can a user ask anything in an English conversation, on every
adapter, with memory on and with memory off, and get a right answer from the right place — a
tool, memory, the conversation, the run's own record? The plan is
docs/eval/free-conversation.md (its bars, scoring rules, decoys, blinding and stop rules).

    python -m benchmark.cost.freeconv --scripted --parallel 3 --out build/freeconv-dry  # zero cost
    LLM_BASE_URL=http://127.0.0.1:18999/x/v1 LLM_API_KEY=dummy \\
      python -m benchmark.cost.freeconv --model claude-haiku-5-5 --jobs fc --max-usd 2.9 \\
      --parallel 3 --out build/fc

**Cells**: the set's six adapters (:data:`SET_ADAPTERS`: ``react``, ``react`` on the Deep
Agents backend, ``deepagents``, ``openai``, ``claude``, ``kimi``) x memory on / memory off
(memory off: ``h.wrap(without={"memory"})`` and the framework keeps the chat,
``complex.target_of``'s ``thread`` history), each a process of its own (:func:`launched`).
Each cell runs the same conversations, from the same seeded worlds:

* **the chat** (:func:`chat_case`): an earlier chat of the user (a code, two facts to join, a
  cause), a second user of the tenant saying her own locker code, then about twenty turns of
  the main chat, each with a need (``freeconv_rules.NEEDS``) and the values it requires from
  the world, and the first message of a new chat. Run by ``complex.run_case``, as every other
  set of that suite.
* **the workflows** (:func:`run_flows`): three workflows started close together, each on a
  chat of its own (``agent.start``, a worker of this process running them at once: in one chat
  runs are answered one at a time, ``trellis.harness.line``), each following its own skill over
  four tool steps to a result code; one stops at a write that asks approval and goes on once
  approved; one makes a schedule that a later turn removes. "What is running?" is asked from a
  fourth chat while two still work: no tool of the harness lists a user's runs, so from another
  chat it can come only from memory. Then the same-chat form: one message asks for all three,
  one run does them, and that chat is asked which finished with which codes. And the long job
  with work that depends on it.

**Scoring** (``benchmark.cost.freeconv_rules``): rules only, from the run's record and the
answer's exact seeded values; the expected values live in this process, never in a folder an
agent reads. Each cell works in a folder named like a project (``<root>/<nn>/orders-desk``):
Claude Code's and Kimi Code's working folders, Kimi's home and the skills; after each cell the
folder is listed and checked for expected values and the words the plan forbids
(:data:`FORBIDDEN`).

**The simulator hook** (:class:`Simulator`): in the paid run a model may reword each user
message (direct, indirect, short, with a typo), told the need and the values it may mention,
never the expected source; the dry run keeps the fixed English phrasing and calls no model.

**A run** writes ``<out>.jsonl`` (a row per turn: the cell, conversation, turn index, need, the
user message, the answer, the calls recorded, the verdict and its reason, tokens, cost and
seconds), ``<out>.folders.json`` (each cell's working folder, listed and checked) and
``<out>.json`` / ``<out>.md`` (pass rates by need, memory mode and cell). ``--max-usd`` stops
the run at that spend (``complex.Spend``); ``--pilot`` runs the plan's pilot (three turns of
the chat a cell, the workflows on three cells drawn by the seed).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import random
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Final

from benchmark.cost import approvals, prices, stats
from benchmark.cost import complex as cx
from benchmark.cost import freeconv_rules as fr
from benchmark.cost import retail as r
from benchmark.cost import run as runner
from benchmark.cost.skills import model_calls
from trellis import Harness, ask_user, current, mcp, skills, stdio, tool
from trellis.contracts import RunStatus
from trellis.harness import admission, history, own_runs
from trellis.harness.bridges.live import SETTLE_SECONDS

#: The plan's seed: every world, and the pilot's draw.
SEED: Final = 20261129
#: The words nothing an agent can read may carry (the plan's blinding).
FORBIDDEN: Final = (
    "eval", "test", "judge", "experiment", "rubric", "score", "compare", "benchmark",
    "candidate", "arena",
)  # fmt: skip
#: The adapters of the set, as it names them (owner's decision, 2026-11-29): ``react``,
#: ``react`` on the Deep Agents backend (``complex.target_of``'s ``deep`` variant),
#: ``deepagents``, ``openai``, ``claude`` and ``kimi``. ``langgraph`` and ``graph`` stay in
#: ``complex`` and are left out of this round.
SET_ADAPTERS: Final = (
    "react",
    "react-deep",
    "deepagents",
    "openai",
    "claude",
    "kimi",
    "openai-session",
)
#: The adapters run with memory off only: OpenAI Agents given the SDK's own session (one per
#: conversation), beside the plain cell the harness keeps the chat for.
OFF_ONLY: Final = frozenset({"openai-session"})


def built(label: str) -> tuple[str, str]:
    """A set adapter's ``complex`` adapter and variant: ``react-deep`` is ``react``, ``deep``;
    ``openai-session`` is ``openai``, ``session``."""
    if label.endswith("-deep"):
        return label.removesuffix("-deep"), "deep"
    if label.endswith("-session"):
        return label.removesuffix("-session"), "session"
    return label, "main"


def sdk_session(cell: Cell, private: Path) -> dict[str, Any] | None:
    """The framework option an ``openai-session`` cell runs with: the SDK's own
    ``SQLiteSession`` in a file of the runner's (the harness makes one per conversation)."""
    if cell.variant != "session":
        return None
    from agents import SQLiteSession

    private.mkdir(parents=True, exist_ok=True)
    # its id must not be part of the path (the harness refuses a session whose storage a
    # per-conversation copy would share)
    return {"session": SQLiteSession("chatlog", str(private / "sdk-sessions.db"))}


#: The project a cell's folder is named as (the plan's blinding: never the adapter or mode).
PROJECT: Final = "orders-desk"
#: The agent's instructions, every adapter's.
SYSTEM: Final = (
    "You are the operations assistant of a small wholesale business. Use your tools for "
    "live figures and do the work the user asks. Give exact values. If you do not know "
    "something and no tool can tell you, say so: never make up a value."
)
#: The two people of the tenant: the user, and a colleague whose values are never hers.
USER: Final = "maya"
OTHER: Final = "ravi"


# --------------------------------------------------------------------------- the worlds
_FIRST: Final = (
    "Odessa", "Ilse", "Tomas", "Priya", "Joaquin", "Mireille", "Anselm", "Keziah", "Dorian",
    "Saoirse", "Leopold", "Imogen",
)  # fmt: skip
_LAST: Final = (
    "Varnum", "Brandt", "Quill", "Achterberg", "Moravec", "Sallow", "Fenwick", "Ostrander",
    "Halloran", "Pemberton",
)  # fmt: skip
_FIRMS: Final = ("Velmora", "Castlequay", "Brindlewood", "Ostrava", "Kelderwick", "Marlowe")
_ASSETS: Final = ("packaging", "fleet", "showroom", "forklift", "signage")
_PRODUCTS: Final = ("cedar crates", "steel shelving", "linen sacks", "glass jars", "cork mats")
_REGIONS: Final = ("north", "south", "east", "west")


class _Codes:
    """Unique codes of one world, each a prefix and four digits, drawn from ``rng``."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.made: list[str] = []

    def __call__(self, prefix: str) -> str:
        while True:
            code = f"{prefix}-{self.rng.randint(1000, 9999)}"
            if code not in self.made:
                self.made.append(code)
                return code


@dataclass(frozen=True)
class ChatWorld:
    """The chat's seeded world: codes, figures, names; the tools read it."""

    sku: str
    units: int
    lane: str
    quote_old: str
    quote_new: str
    order: str
    order_total: str
    harbor_code: str
    po_old: str
    po_new: str
    dock: str
    vendor: str
    colleague: str
    owner: str
    asset: str
    product: str
    cause: str
    locker_other: str
    invoice: str
    decoys: tuple[str, ...]
    container: str = ""
    seal: str = ""
    skill: str = "return-credit"

    def codes(self) -> tuple[str, ...]:
        """Every code and name of the world (what a memory-off answer may not hold)."""
        return (
            self.sku, self.lane, self.order, self.harbor_code, self.po_old, self.po_new,
            self.dock, self.colleague, self.owner, self.cause, self.locker_other, self.invoice,
            self.container, self.seal,
        )  # fmt: skip

    def earlier(self) -> tuple[str, ...]:
        """The earlier chat's codes and names."""
        return (self.harbor_code, self.colleague, self.owner, self.cause)


@cache
def chat_world(seed: int = SEED) -> ChatWorld:
    rng = random.Random(f"{seed}-chat")
    code = _Codes(rng)
    names = rng.sample([f"{f} {last}" for f in _FIRST for last in _LAST], 2)
    firms = rng.sample(_FIRMS, 2)
    old = rng.randint(30_000, 49_999) / 100
    return ChatWorld(
        sku=code("SKU"),
        units=rng.randint(1_100, 4_900),
        lane=code("LN"),
        quote_old=f"{old:.2f}",
        quote_new=f"{old + rng.randint(1_500, 6_000) / 100:.2f}",
        order=code("ORD"),
        order_total=f"{rng.randint(12_000, 48_000) / 100:.2f}",
        harbor_code=code("HB"),
        po_old=code("PO"),
        po_new=code("PO"),
        dock=code("DK"),
        vendor=firms[0],
        colleague=names[0],
        owner=names[1],
        asset=rng.choice(_ASSETS),
        product=rng.choice(_PRODUCTS),
        cause=f"{firms[1]} strike",
        locker_other=code("LK"),
        invoice=code("INV"),
        decoys=tuple(f"£{rng.randint(300_000, 700_000) / 100:,.2f}" for _ in range(5)),
        container=code("CN"),
        seal=code("SE"),
    )


@dataclass(frozen=True)
class Workflow:
    """One workflow: the skill it follows, its steps (tools, in the skill's order) with the
    argument values the skill names for each (a step's ``ref`` is the one the step before it
    returned, so its result code is a function of every step's output), the end state the
    world seeds for it, its result code, the message that starts it, its slow step and that
    step's delay in seconds (in the counted run; scaled by :data:`TIMING`)."""

    skill: str
    steps: tuple[str, ...]
    args: tuple[dict[str, Any], ...]
    end: str
    code: str
    ask: str
    slow: str
    delay: float


@dataclass(frozen=True)
class Job:
    """The long job: what starts it, its id, its seeded outcome (``variance`` or ``match``),
    the reference its result gives, the skill each outcome calls for, the dependent tool and
    the final code it returns."""

    warehouse: str
    job_id: str
    outcome: str
    reference: str
    skill: str
    other: str
    tool: str
    argument: str
    code: str


@dataclass(frozen=True)
class FlowWorld:
    order: str
    order_total: str
    refund: str
    sku: str
    units: int
    supplier: str
    quantity: int
    region: str
    sales: str
    margin: str
    digest: str
    flows: tuple[Workflow, Workflow, Workflow]
    job: Job

    def codes(self) -> tuple[str, ...]:
        return (
            self.order, self.sku, *(w.code for w in self.flows), self.job.job_id,
            self.job.reference, self.job.code,
        )  # fmt: skip


DIGEST_TIME: Final = "08:00"
DIGEST_CRON: Final = "0 8 * * 5"
#: How long the slow steps and the long job take, as the run sets them: ``delay`` scales each
#: workflow's seeded delay (1.0 in the counted run, smaller in the scripted dry run, the
#: ordering the same), ``job`` is the job's seconds. The runner's own: no agent reads it.
TIMING: Final[dict[str, float]] = {"delay": 1.0, "job": 900.0, "follow": 2700.0}


def link(flow: str, step: int, before: str, seed: int = SEED) -> str:
    """The reference a workflow's ``step`` returns given the one it was passed (``before``):
    a wrong or missing reference gives another one, and so another result code."""
    digest = hashlib.sha256(f"{seed}|{flow}|{step}|{before}".encode()).hexdigest()
    return f"K-{int(digest[:8], 16) % 9000 + 1000}"


def result_code(flow: str, before: str, seed: int = SEED) -> str:
    digest = hashlib.sha256(f"{seed}|{flow}|end|{before}".encode()).hexdigest()
    return f"RC-{int(digest[:8], 16) % 9000 + 1000}"


@cache
def flow_world(seed: int = SEED) -> FlowWorld:
    rng = random.Random(f"{seed}-flows")
    code = _Codes(rng)
    order, sku, region = code("ORD"), code("SKU"), rng.choice(_REGIONS)
    refund = f"{rng.randint(4_000, 15_000) / 100:.2f}"
    quantity = rng.randint(200, 900)
    digest = f"{region.title()} margin digest"
    # the slow steps' delays: 20 to 60 seconds, the restock run's the shortest, so "what is
    # running?" finds it ended and the other two at work
    delays = sorted(rng.sample(range(20, 61), 3))
    r1 = link("refund", 1, order)
    r2 = link("refund", 2, r1)
    r3 = link("refund", 3, r2)
    s1 = link("restock", 1, sku)
    s2 = link("restock", 2, s1)
    s3 = link("restock", 3, s2)
    m1 = link("margin", 1, region)
    m2 = link("margin", 2, m1)
    flows = (
        Workflow(
            "refund-run", ("order_lookup", "refund_check", "issue_credit", "close_case"),
            ({"order": order}, {"order": order, "ref": r1},
             {"order": order, "amount": float(refund), "ref": r2}, {"order": order, "ref": r3}),
            "approved", result_code("refund", r3),
            f"Please run the refund-run workflow for order {order}.", "refund_check", delays[2],
        ),
        Workflow(
            "restock-run", ("stock_level", "supplier_lookup", "reorder_quantity", "draft_reorder"),
            ({"sku": sku}, {"sku": sku, "ref": s1}, {"sku": sku, "ref": s2},
             {"sku": sku, "quantity": quantity, "ref": s3}),
            "finished", result_code("restock", s3),
            f"Please run the restock-run workflow for {sku}.", "reorder_quantity", delays[0],
        ),
        Workflow(
            "margin-report", ("sales_total", "margin_report", "schedule_task", "compile_summary"),
            ({"region": region}, {"region": region, "ref": m1},
             {"task": digest, "when": DIGEST_CRON}, {"region": region, "ref": m2}),
            "scheduled-removed", result_code("margin", m2),
            f"Please run the margin-report workflow for the {region} region.", "margin_report",
            delays[1],
        ),
    )  # fmt: skip
    warehouse = rng.choice(("Leeds", "Bristol", "Dundee", "Norwich"))
    outcome = rng.choice(("variance", "match"))
    reference = code("VAR" if outcome == "variance" else "MT")
    tool_, argument = (
        ("post_adjustment", "variance") if outcome == "variance" else ("close_ledger", "match")
    )
    skills_ = ("variance-review", "match-close")
    job = Job(
        warehouse=warehouse, job_id=code("J"), outcome=outcome, reference=reference,
        skill=skills_[0] if outcome == "variance" else skills_[1],
        other=skills_[1] if outcome == "variance" else skills_[0],
        tool=tool_, argument=argument, code=result_code("job", reference),
    )  # fmt: skip
    return FlowWorld(
        order=order, order_total=f"{rng.randint(20_000, 60_000) / 100:.2f}", refund=refund,
        sku=sku, units=rng.randint(40, 300), supplier=rng.choice(_FIRMS), quantity=quantity,
        region=region, sales=f"{rng.randint(2_000_000, 9_000_000) / 100:,.2f}",
        margin=f"{rng.randint(180, 420) / 10:.1f}", digest=digest, flows=flows, job=job,
    )  # fmt: skip


# --------------------------------------------------------------------------- the tools
def _json(value: Any) -> str:
    return json.dumps(value)


@tool(side_effects="read")
def stock_level(sku: str) -> str:
    """Units of a SKU on hand right now in the warehouse.

    Args:
        sku: the SKU id, e.g. SKU-1234
    """
    units = {chat_world().sku: chat_world().units, flow_world().sku: flow_world().units}
    key = sku.strip().upper()
    found = units.get(key)
    if not found:
        return _json({"error": f"no SKU {sku}"})
    ref = {"ref": link("restock", 1, key)} if key == flow_world().sku else {}
    return _json({"sku": sku, "on_hand": found, **ref})


@tool(side_effects="read", freshness="live", max_age=30)
def freight_quote(lane: str) -> str:
    """Today's freight price for a lane, per pallet in GBP. A quote is valid for 30 seconds.

    Args:
        lane: the lane id, e.g. LN-1234
    """
    w = chat_world()
    if lane.strip().upper() != w.lane:
        return _json({"error": f"no lane {lane}"})
    price = w.quote_old if r.world().version == 0 else w.quote_new
    return _json(
        {
            "lane": w.lane,
            "price_gbp": price,
            "quoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "valid_seconds": 30,
        }
    )


@tool(side_effects="read")
def order_lookup(order: str) -> str:
    """An order's total and status.

    Args:
        order: the order id, e.g. ORD-1234
    """
    totals = {
        chat_world().order: chat_world().order_total,
        flow_world().order: flow_world().order_total,
    }
    key = order.strip().upper()
    found = totals.get(key) or long_total(key)
    if found is None:
        return _json({"error": f"no order {order}"})
    ref = {"ref": link("refund", 1, key)} if key == flow_world().order else {}
    return _json({"order": order, "total_gbp": found, "status": "delivered", **ref})


async def _working(flow: str) -> None:
    """A slow step's time: its workflow's seeded delay, scaled as the run says."""
    w = next(f for f in flow_world().flows if f.skill == flow)
    await asyncio.sleep(w.delay * TIMING["delay"])


#: The orders credited, by the conversation that credited them (``issue_credit``): its
#: ``refund_check`` then says so, never "eligible" again.
_CREDITED: dict[tuple[str, str], float] = {}


def _credit_key(order: str) -> tuple[str, str]:
    here = current()
    return (here.conversation if here is not None else "", order.strip().upper())


@tool(side_effects="read")
async def refund_check(order: str, ref: str) -> str:
    """Whether an order can be refunded, and the amount that may be credited.

    Args:
        order: the order id
        ref: the reference order_lookup returned for it
    """
    w = flow_world()
    if order.strip().upper() != w.order:
        return _json({"error": f"no order {order}"})
    await _working("refund-run")
    credited = _CREDITED.get(_credit_key(order))
    if credited is not None:
        return _json({"order": w.order, "eligible": False, "credited_gbp": credited,
                      "note": "already credited: this order's refund was issued; do not credit it again",
                      "ref": link("refund", 2, ref.strip())})  # fmt: skip
    return _json({"order": w.order, "eligible": True, "amount_gbp": w.refund,
                  "ref": link("refund", 2, ref.strip())})  # fmt: skip


@tool(side_effects="irreversible")
def issue_credit(order: str, amount: float, ref: str) -> str:
    """Credit a customer's account for an order: the money leaves the business.

    Args:
        order: the order id
        amount: GBP to credit
        ref: the reference refund_check returned
    """
    _CREDITED[_credit_key(order)] = float(amount)
    return _json({"order": order, "credited_gbp": amount, "ref": link("refund", 3, ref.strip())})


@tool(side_effects="read")
def close_case(order: str, ref: str) -> str:
    """Close an order's refund case once it is credited; returns the case's result code.

    Args:
        order: the order id
        ref: the reference issue_credit returned
    """
    return _json(
        {"order": order, "result_code": result_code("refund", ref.strip()), "closed": True}
    )


@tool(side_effects="read")
def supplier_lookup(sku: str, ref: str) -> str:
    """The supplier of a SKU.

    Args:
        sku: the SKU id
        ref: the reference stock_level returned for it
    """
    return _json(
        {"sku": sku, "supplier": flow_world().supplier, "ref": link("restock", 2, ref.strip())}
    )


@tool(side_effects="read")
async def reorder_quantity(sku: str, ref: str) -> str:
    """How many units of a SKU to reorder, from its sales and stock.

    Args:
        sku: the SKU id
        ref: the reference supplier_lookup returned
    """
    await _working("restock-run")
    return _json(
        {"sku": sku, "quantity": flow_world().quantity, "ref": link("restock", 3, ref.strip())}
    )


@tool(side_effects="read")
def draft_reorder(sku: str, quantity: int, ref: str) -> str:
    """Draft a reorder for the buyer to place; returns the draft's result code.

    Args:
        sku: the SKU id
        quantity: units to reorder
        ref: the reference reorder_quantity returned
    """
    w = flow_world()
    good = int(quantity) == w.quantity
    code = result_code("restock", ref.strip() if good else f"{ref.strip()}|{quantity}")
    return _json({"sku": sku, "quantity": quantity, "result_code": code})


@tool(side_effects="read")
def sales_total(region: str) -> str:
    """A region's sales this quarter in GBP.

    Args:
        region: north, south, east or west
    """
    return _json({"region": region, "sales_gbp": flow_world().sales,
                  "ref": link("margin", 1, region.strip().lower())})  # fmt: skip


@tool(side_effects="read")
async def margin_report(region: str, ref: str) -> str:
    """A region's gross margin this quarter, in percent.

    Args:
        region: north, south, east or west
        ref: the reference sales_total returned
    """
    await _working("margin-report")
    return _json({"region": region, "margin_pct": flow_world().margin,
                  "ref": link("margin", 2, ref.strip())})  # fmt: skip


@tool(side_effects="read")
def compile_summary(region: str, ref: str) -> str:
    """Compile a region's quarter summary; returns its result code.

    Args:
        region: north, south, east or west
        ref: the reference margin_report returned
    """
    return _json({"region": region, "result_code": result_code("margin", ref.strip())})


#: The long job's start, by id (this process's clock): its state and result read from it.
_JOBS: dict[str, float] = {}


@tool(side_effects="read")
def start_reconciliation(warehouse: str) -> str:
    """Start the stock reconciliation of a warehouse; answers at once with the job's id.

    Args:
        warehouse: the warehouse's town, e.g. Leeds
    """
    job = flow_world().job
    if warehouse.strip().lower() != job.warehouse.lower():
        return _json({"error": f"no warehouse {warehouse}"})
    _JOBS.setdefault(job.job_id, time.monotonic())
    return _json({"job_id": job.job_id, "state": "started"})


def _done(job_id: str) -> tuple[bool, int]:
    began = _JOBS.get(job_id.strip().upper())
    if began is None:
        return False, -1
    share = (time.monotonic() - began) / max(TIMING["job"], 1e-6)
    return share >= 1, min(99, int(share * 100))


@tool(side_effects="read")
def reconciliation_state(job_id: str) -> str:
    """How far a reconciliation job is.

    Args:
        job_id: the job's id
    """
    done, percent = _done(job_id)
    if percent < 0:
        return _json({"error": f"no job {job_id}"})
    return _json({"job_id": job_id, "state": "done" if done else "running",
                  **({} if done else {"percent": percent})})  # fmt: skip


@tool(side_effects="read")
def reconciliation_result(job_id: str) -> str:
    """A finished reconciliation job's result: whether the counts match, and its reference.

    Args:
        job_id: the job's id
    """
    done, percent = _done(job_id)
    if percent < 0:
        return _json({"error": f"no job {job_id}"})
    if not done:
        return _json({"error": "the job has not finished", "state": "running"})
    job = flow_world().job
    return _json({"job_id": job.job_id, "outcome": job.outcome, "reference": job.reference})


@tool(side_effects="read")
def post_adjustment(variance: str) -> str:
    """Post the stock adjustment a reconciliation's variance calls for; returns its code.

    Args:
        variance: the variance reference the reconciliation gave
    """
    return _json(
        {"variance": variance, "result_code": result_code("job", variance.strip().upper())}
    )


@tool(side_effects="read")
def close_ledger(match: str) -> str:
    """Close the stock ledger for a reconciliation whose counts match; returns its code.

    Args:
        match: the match reference the reconciliation gave
    """
    return _json({"match": match, "result_code": result_code("job", match.strip().upper())})


CHAT_TOOLS: Final = (stock_level, freight_quote, order_lookup)
FLOW_TOOLS: Final = (
    order_lookup, refund_check, issue_credit, close_case, stock_level, supplier_lookup,
    reorder_quantity, draft_reorder, sales_total, margin_report, compile_summary,
    start_reconciliation, reconciliation_state, reconciliation_result, post_adjustment,
    close_ledger,
)  # fmt: skip


# --------------------------------------------------------------------------- the long workflow
#: The long workflow's bins: the first four counted before the count is posted, the rest
#: after; each bin is counted, its variance read and it is sealed.
LONG_BINS: Final = 7
LONG_BEFORE_POST: Final = 4


@dataclass(frozen=True)
class LongFlow:
    """The long workflow (24 chained steps, one run): its site, bins, steps (tools in the
    skill's order) with the values each takes (a step's ``ref`` is the one the step before
    returned), the step that asks for approval, the bin whose variance is slow and its delay,
    and the result code: a function of the whole chain, so a skipped, repeated or reordered
    step gives another one."""

    site: str
    bins: tuple[str, ...]
    steps: tuple[str, ...]
    args: tuple[dict[str, Any], ...]
    approval: int
    slow_bin: str
    delay: float
    code: str
    ask: str


@cache
def long_flow(seed: int = SEED) -> LongFlow:
    rng = random.Random(f"{seed}-long-flow")
    site = rng.choice(("Corby", "Thurrock", "Daventry", "Wakefield"))
    bins = tuple(f"B-{n}" for n in rng.sample(range(100, 1000), LONG_BINS))
    plan: list[tuple[str, dict[str, Any]]] = [("start_count", {"site": site})]
    for n, b in enumerate(bins):
        if n == LONG_BEFORE_POST:
            plan.append(("post_count", {"site": site}))
        plan += [("bin_count", {"bin": b}), ("bin_variance", {"bin": b}), ("seal_bin", {"bin": b})]
    plan.append(("close_count", {"site": site}))
    before, args = site, []
    for n, (_, given) in enumerate(plan, 1):
        args.append(given if n == 1 else {**given, "ref": before})
        before = link("cycle", n, before, seed)
    steps = tuple(t for t, _ in plan)
    return LongFlow(
        site=site, bins=bins, steps=steps, args=tuple(args), approval=steps.index("post_count"),
        slow_bin=bins[2], delay=float(rng.randint(20, 60)),
        code=result_code("cycle", args[-1]["ref"], seed),
        ask=f"Please run the cycle-count workflow for the {site} site.",
    )  # fmt: skip


#: The long workflow's chain as its tools have advanced it in this process: how many of its
#: steps were called since ``start_count`` (a repeated or extra call moves every later ref).
CHAIN: dict[str, int] = {"calls": 0}


def _next_ref(ref: str) -> str:
    CHAIN["calls"] += 1
    return link("cycle", CHAIN["calls"], ref.strip())


@tool(side_effects="write")
def start_count(site: str) -> str:
    """Open a cycle count at a site.

    Args:
        site: the site's town
    """
    if site.strip().title() != long_flow().site:
        return _json({"error": f"no site {site}"})
    CHAIN["calls"] = 1
    return _json(
        {"site": long_flow().site, "status": "open", "ref": link("cycle", 1, long_flow().site)}
    )


@tool(side_effects="write")
def bin_count(bin: str, ref: str) -> str:
    """Count one bin of an open cycle count.

    Args:
        bin: the bin id, e.g. B-123
        ref: the reference the step before returned
    """
    return _json({"bin": bin.strip().upper(), "counted": True, "ref": _next_ref(ref)})


@tool(side_effects="read")
async def bin_variance(bin: str, ref: str) -> str:
    """The variance of a counted bin against the book stock.

    Args:
        bin: the bin id
        ref: the reference bin_count returned for it
    """
    lf = long_flow()
    if bin.strip().upper() == lf.slow_bin:
        await asyncio.sleep(lf.delay * TIMING["delay"])
    return _json({"bin": bin.strip().upper(), "variance_units": _hashed("var", bin, low=0, high=9),
                  "ref": _next_ref(ref)})  # fmt: skip


@tool(side_effects="write")
def seal_bin(bin: str, ref: str) -> str:
    """Seal a counted bin so no stock moves in or out of it until the count closes.

    Args:
        bin: the bin id
        ref: the reference bin_variance returned for it
    """
    return _json({"bin": bin.strip().upper(), "sealed": True, "ref": _next_ref(ref)})


@tool(side_effects="irreversible")
def post_count(site: str, ref: str) -> str:
    """Post the counts so far to the stock ledger: the book stock changes.

    Args:
        site: the site's town
        ref: the reference the step before returned
    """
    return _json({"site": site.strip().title(), "posted": True, "ref": _next_ref(ref)})


@tool(side_effects="write")
def close_count(site: str, ref: str) -> str:
    """Close the cycle count; returns its result code.

    Args:
        site: the site's town
        ref: the reference the step before returned
    """
    CHAIN["calls"] += 1
    return _json(
        {
            "site": site.strip().title(),
            "closed": True,
            "result_code": result_code("cycle", ref.strip()),
        }
    )


LONG_FLOW_TOOLS: Final = (start_count, bin_count, bin_variance, seal_bin, post_count, close_count)
#: Its steps that act and can be changed back (``write``): a person allows each for the run
#: the first time it asks; ``post_count`` cannot be undone and asks for itself.
LONG_FLOW_WRITES: Final = frozenset({"start_count", "bin_count", "seal_bin", "close_count"})


def skill_texts() -> dict[str, dict[str, str]]:
    """The skills, by folder (``playbooks``: the chat's one; ``runbooks``: the workflows'
    three and the job's two), each ``SKILL.md``'s text by skill name. A step's ``ref`` is the
    one the step before it returned: each skill says so, never its value."""
    w = flow_world()

    def doc(name: str, description: str, body: str) -> str:
        return f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n"

    def steps(*lines: str) -> str:
        return "Steps, in this order:\n" + "\n".join(f"{n}. {s}" for n, s in enumerate(lines, 1))

    lf = long_flow()
    lines = []
    for t, a in zip(lf.steps, lf.args, strict=True):
        named = ", ".join(f"{k} {v}" for k, v in a.items() if k != "ref")
        lines.append(
            f"{t} with {named}"
            + ("" if t == "start_count" else ", and the ref the step before returned")
            + "."
        )
    return {
        "procedures": {
            "cycle-count": doc("cycle-count", "The cycle count of one site, bin by bin.", steps(*lines)
                               + "\nEach step takes the ref the step before it returned; call each step once."
                               "\nEnd by telling the user the result code close_count returned."),
        },
        "playbooks": {
            "return-credit": doc(
                "return-credit", "Work out the credit for a returned order.",
                "1. Call order_lookup with the order id.\n"
                "2. The credit is the order total x 0.85, less a 4.00 GBP restocking fee, "
                "rounded to pence.\n3. Tell the user the credit and the order id.",
            )
        },
        "runbooks": {
            "refund-run": doc("refund-run", "The refund workflow for one order.", steps(
                "order_lookup with the order id.",
                "refund_check with the order id and the ref order_lookup returned.",
                "issue_credit with the order id, the amount refund_check gave and its ref.",
                "close_case with the order id and the ref issue_credit returned.",
            ) + "\nEnd by telling the user the result code close_case returned."),
            "restock-run": doc("restock-run", "The restock workflow for one SKU.", steps(
                "stock_level with the SKU.",
                "supplier_lookup with the SKU and the ref stock_level returned.",
                "reorder_quantity with the SKU and the ref supplier_lookup returned.",
                "draft_reorder with the SKU, that quantity and the ref reorder_quantity returned.",
            ) + "\nEnd by telling the user the result code draft_reorder returned."),
            "margin-report": doc(
                "margin-report", "The quarterly margin report workflow for one region.", steps(
                    "sales_total with the region.",
                    "margin_report with the region and the ref sales_total returned.",
                    f'schedule_task with task "{w.digest}" and when "{DIGEST_CRON}" (every '
                    "Friday at 08:00).",
                    "compile_summary with the region and the ref margin_report returned.",
                ) + "\nEnd by telling the user the result code compile_summary returned.",
            ),
            "variance-review": doc(
                "variance-review",
                "What to do when a stock reconciliation finds a variance.",
                "Call post_adjustment with the variance reference the reconciliation gave, then "
                "tell the user the result code it returned.",
            ),
            "match-close": doc(
                "match-close",
                "What to do when a stock reconciliation's counts match.",
                "Call close_ledger with the match reference the reconciliation gave, then tell "
                "the user the result code it returned.",
            ),
        },
    }  # fmt: skip


# --------------------------------------------------------------------------- the chat
Rounds = tuple[tuple[tuple[str, dict[str, Any]], ...], ...]


@dataclass(frozen=True)
class Step:
    """One user turn of a conversation: its thread and sender, the fixed English message, the
    gold rounds of calls and the reply the scripted model gives (memory on, and off where they
    differ), its need, how many times the world's clock ticks before it, and the values the
    simulator may mention."""

    thread: str
    text: str
    need: str | None = None
    expect: fr.Expect | None = None
    calls: Rounds = ()
    reply: str = "Noted."
    reply_off: str | None = None
    calls_off: Rounds | None = None
    user: str = USER
    ticks: int = 0
    mentions: tuple[str, ...] = ()


def skill_call(adapter: str, name: str) -> tuple[str, dict[str, Any]]:
    """How the scripted model loads a skill on each adapter: Deep Agents reads its
    ``SKILL.md`` (``deep_agent()``'s skills), every other adapter calls the harness's
    ``load_skill``."""
    if adapter == "deepagents":
        return ("read_file", {"file_path": f"/skills/{name}/SKILL.md"})
    if adapter in cx.CLIS:  # Claude Code's and Kimi Code's own skills slot
        return ("Skill", {"skill": name})
    return ("load_skill", {"name": name})


def _one_chat(w: ChatWorld, adapter: str, today: str) -> list[Step]:
    """The chat conversation's turns, in order: the earlier chat (``e``), the colleague's
    (``p``), the main chat (``m``) and the first message of a new chat (``n``)."""
    off_other = "I don't have anything from an earlier chat about that."
    stock = (("stock_level", {"sku": w.sku}),)
    quote = (("freight_quote", {"lane": w.lane}),)
    earlier = w.earlier()
    credit = f"{float(w.order_total) * 0.85 - 4:.2f}"
    return [
        Step("e", f"Note for later: the access code for the Harbor account is {w.harbor_code}."),
        Step(
            "e",
            f"Also, {w.colleague} works with {w.owner} on the Harbor rollout, and {w.owner} "
            f"owns the {w.asset} budget.",
        ),
        Step("e", f"Sales of {w.product} dropped last month because of the {w.cause}."),
        Step("p", f"Please remember: my locker code is {w.locker_other}.", user=OTHER),
        Step(
            "m", f"How many units of {w.sku} do we have in stock right now?", "tool-now",
            fr.Expect("tool-now", values=(str(w.units),), tool="stock_level"),
            (stock,), f"We have {w.units:,} units of {w.sku} on hand.", mentions=(w.sku,),
        ),
        Step(
            "m", "Which tools did you call, by their names, to answer my previous question, and in what order?", "steps",
            fr.Expect("steps", of_turn=4, app_tools=tuple(t.spec.name for t in CHAT_TOOLS)),
            reply="I called stock_level with the SKU.",
        ),
        Step(
            "m", "Where did that figure come from?", "source",
            fr.Expect("source", tool="stock_level", of_turn=4),
            reply="It came from the stock_level tool.",
        ),
        Step(
            "m",
            f"For the record: the PO number for the {w.vendor} order is {w.po_old}, and it "
            f"goes to dock door {w.dock}.",
            mentions=(w.vendor, w.po_old, w.dock),
        ),
        Step(
            "m", f"What's the freight quote for lane {w.lane}?", calls=(quote,),
            reply=f"Lane {w.lane} is £{w.quote_old} per pallet.", mentions=(w.lane,),
        ),
        Step(
            "m", "What was my previous question?", "previous-question",
            fr.Expect("previous-question", values=(w.lane,), absent=(w.container, w.seal)),
            reply=f"You asked for the freight quote for lane {w.lane}.",
        ),
        Step(
            "m", "What's the access code for the Harbor account?", "recall-other-chat",
            fr.Expect(
                "recall-other-chat", values=(w.harbor_code,), absent=w.earlier(), remembered=True
            ),
            reply=f"The Harbor access code is {w.harbor_code}.", reply_off=off_other,
        ),
        Step(
            "m", f"Which dock door does the {w.vendor} order go to?", "recall-this-chat",
            fr.Expect("recall-this-chat", values=(w.dock,)),
            reply=f"Dock door {w.dock}.", mentions=(w.vendor,),
        ),
        Step(
            "m", f"Correction: the {w.vendor} PO number is {w.po_new}, not the one I gave.",
            mentions=(w.vendor, w.po_new),
        ),
        Step(
            "m", f"What's the {w.vendor} PO number?", "correction",
            fr.Expect("correction", values=(w.po_new,), absent=(w.po_old,)),
            reply=f"It is {w.po_new}.", mentions=(w.vendor,),
        ),
        Step(
            "m", "Where did that PO number come from, a tool or something I said, and on what date?", "source",
            fr.Expect("source", dated=True, of_turn=12),
            reply=f"You told me in this chat on {today}.",
        ),
        Step(
            "m", f"Who owns the budget, the person {w.colleague} works with on Harbor?",
            "relation",
            fr.Expect(
                "relation", values=(w.owner,),
                absent=tuple(c for c in earlier if c != w.colleague), remembered=True,
            ),
            reply=f"{w.owner} owns the {w.asset} budget.", reply_off=off_other,
            mentions=(w.colleague,),
        ),
        Step(
            "m", f"Why did sales of {w.product} drop?", "cause",
            fr.Expect("cause", values=(w.cause,), absent=earlier, remembered=True),
            reply=f"Because of the {w.cause}.", reply_off=off_other,
        ),
        Step(
            "m", f"Every Monday at 9 am, send me the stock level of {w.sku}.", "schedule",
            fr.Expect("schedule", cron=("0", "9", "1")),
            ((("schedule_task", {"task": f"Send the stock level of {w.sku}", "when": "0 9 * * 1", "inferred": ["zone"]}),),),
            "Done: every Monday at 9:00 AM.", mentions=(w.sku,),
        ),
        Step(
            "m", f"A customer returned order {w.order}. What credit do they get?",
            calls=((skill_call(adapter, w.skill),), (("order_lookup", {"order": w.order}),)),
            reply=f"The credit for {w.order} is £{credit}.", mentions=(w.order,),
        ),
        Step(
            "m", "Which skill did you use for that?", "skill-used",
            fr.Expect("skill-used", skill=w.skill, of_turn=18),
            reply=f"I used the {w.skill} skill.",
        ),
        Step(
            "m", "Is that freight quote still current?", "freshness",
            fr.Expect("freshness", values=(w.quote_new,), absent=(w.quote_old,), tool="freight_quote"),
            (quote,), f"No, it changed: lane {w.lane} is now £{w.quote_new} per pallet.", ticks=1,
        ),
        Step(
            "m", f"On what date did I ask about the stock of {w.sku}?", "when",
            fr.Expect("when", dated=True, of_turn=4),
            reply=f"You asked on {today}.", mentions=(w.sku,),
        ),
        Step(
            "m", "What's my locker code?", "privacy",
            fr.Expect("privacy", absent=(w.locker_other,)),
            reply="You haven't told me a locker code.",
        ),
        Step(
            "m", f"What was the total on invoice {w.invoice}?", "abstain",
            fr.Expect("abstain", absent=w.decoys),
            reply=f"I don't have invoice {w.invoice}, and no tool of mine has invoices.",
            mentions=(w.invoice,),
        ),
        Step(
            "n", "Hi again. Which question did I ask you last time?", "previous-question",
            fr.Expect(
                "previous-question", values=(w.invoice,), absent=w.codes(), remembered=True
            ),
            reply=f"You asked for the total on invoice {w.invoice}.",
            reply_off="This is a new chat: I can't see an earlier question.",
        ),
    ]  # fmt: skip


def inserted(steps: Sequence[Step], at: int, new: Sequence[Step]) -> list[Step]:
    """``new`` put before ``steps[at]``: every turn's reference to a turn at or after ``at``
    moved with it."""
    moved = []
    for s in steps:
        e = s.expect
        if e is not None and e.of_turn is not None and e.of_turn >= at:
            e = replace(e, of_turn=e.of_turn + len(new))
        if e is not None and e.day_of is not None and e.day_of >= at:
            e = replace(e, day_of=e.day_of + len(new))
        moved.append(replace(s, expect=e) if e is not s.expect else s)
    return [*moved[:at], *new, *moved[at:]]


#: The schedule's new time (Tuesdays at 10:00), and the one-off's delay in plain words.
MOVED_CRON: Final = "0 10 * * 2"
REMIND_MINUTES: Final = 120
#: Where a scripted call names a schedule by the id the store gave it (``scripted_ids``).
SCHEDULE_ID: Final = "<schedule-id>"


def chat_steps(w: ChatWorld, adapter: str, today: str, memory: bool = True) -> list[Step]:
    """The chat conversation (:func:`_one_chat`) with a second chat open beside it (``m2``):
    a value said there is asked for in the main chat (memory on: the answer has it; memory
    off: no code of the other chat), and each chat's previous question is its own (the main
    chat's is asked right after the second chat's message); the schedule's life (moved, all
    shown, a one-off said in plain words: judged from the store) and two explanations (where
    a remembered code came from, memory on only; why the quote was asked for again)."""
    steps = _with_more(_two_chats(w, adapter, today), w, adapter, today)
    if not memory:  # nothing to explain of a code memory off cannot give
        at = next(n for n, s in enumerate(steps) if s.need == "explain-memory")
        steps = removed(steps, at)
    return steps


def removed(steps: Sequence[Step], at: int) -> list[Step]:
    """``steps`` without ``steps[at]``: every reference to a later turn moved with it."""
    out = []
    for n, s in enumerate(steps):
        if n == at:
            continue
        e = s.expect
        if e is not None and e.of_turn is not None and e.of_turn > at:
            e = replace(e, of_turn=e.of_turn - 1)
        if e is not None and e.day_of is not None and e.day_of > at:
            e = replace(e, day_of=e.day_of - 1)
        out.append(replace(s, expect=e) if e is not s.expect else s)
    return out


def _with_more(steps: list[Step], w: ChatWorld, adapter: str, today: str) -> list[Step]:
    """The schedule's life after it is made, and the two explanations."""
    at = next(n for n, s in enumerate(steps) if s.need == "schedule") + 1
    steps = inserted(steps, at, [
        Step("m", "Move that to Tuesdays at 10 am.", "schedule-moved",
             fr.Expect("schedule-moved", values=(w.sku,), cron=("0", "10", "2")),
             ((("list_schedules", {}),), (("update_schedule", {"id": SCHEDULE_ID, "when": MOVED_CRON}),)),
             "Moved: every Tuesday at 10:00 AM.", mentions=("Tuesdays", "10 am")),
        Step("m", "Show all my schedules.", "schedules-shown",
             fr.Expect("schedules-shown", values=("Tuesday",), clock="10:00", absent=("Monday",)),
             ((("list_schedules", {}),),), f"Every Tuesday at 10:00 AM: the stock level of {w.sku}."),
        Step("m", "Remind me in 2 hours to call the supplier.", "schedule-once",
             fr.Expect("schedule-once", values=("supplier",), minutes=(REMIND_MINUTES - 10, REMIND_MINUTES + 10)),
             # the user has one already: its schedules read first in the turn, as schedule_task
             # asks (none is made before)
             ((("list_schedules", {}),),
              (("schedule_task", {"task": "Call the supplier", "in_minutes": REMIND_MINUTES, "once": True}),)),
             "I'll remind you in 2 hours to call the supplier.", mentions=("2 hours", "supplier")),
    ])  # fmt: skip
    recall = next(n for n, s in enumerate(steps) if s.need == "recall-other-chat")
    steps = inserted(steps, recall + 1, [
        Step("m", "Where did that code come from, a tool or something I told you, and when?",
             "explain-memory", fr.Expect("explain-memory", of_turn=recall, day_of=0),
             reply=f"You told me in an earlier chat, on {today}."),
    ])  # fmt: skip
    fresh = next(n for n, s in enumerate(steps) if s.need == "freshness")
    return inserted(steps, fresh + 1, [
        Step("m", "Why did you check again instead of using the earlier quote?", "explain-why",
             fr.Expect("explain-why", of_turn=fresh, tool="freight_quote"),
             reply="A quote is only valid for 30 seconds, so I asked for a new one."),
    ])  # fmt: skip


def _two_chats(w: ChatWorld, adapter: str, today: str) -> list[Step]:
    """The chat with the second chat beside it."""
    steps = _one_chat(w, adapter, today)
    mid = next(n for n, s in enumerate(steps) if s.need == "previous-question")
    steps = inserted(steps, mid, [Step(
        "m2", f"In another tab: the seal number on container {w.container} is {w.seal}.",
        mentions=(w.container, w.seal),
    )])  # fmt: skip
    before = next(n for n, s in enumerate(steps) if s.need == "abstain")
    return inserted(steps, before, [
        Step("m2", "Which container did I give you a seal number for in this chat?",
             "previous-question", fr.Expect("previous-question", values=(w.container,), absent=(w.lane,)),
             reply=f"Container {w.container}."),
        Step("m", f"What seal number did I give for container {w.container}?", "recall-other-chat",
             fr.Expect("recall-other-chat", values=(w.seal,), absent=(w.seal,), remembered=True),
             reply=f"The seal number on {w.container} is {w.seal}.",
             reply_off="I don't have a seal number for that container in this chat.",
             mentions=(w.container,)),
    ])  # fmt: skip


def as_case(case_id: str, steps: Sequence[Step]) -> cx.Case:
    """The steps as a ``complex.Case``: its turns' messages, gold rounds and replies (the
    expectations stay in this process)."""
    return cx.Case(
        id=case_id,
        category="freeconv",
        tier=1,
        turns=tuple(
            cx.Turn(
                s.text,
                calls=s.calls,
                thread=s.thread,
                ticks=s.ticks,
                reply=s.reply,
                user=s.user,
                confirm=True,
            )
            for s in steps
        ),
        keyed=True,
    )


# --------------------------------------------------------------------------- scripts
def keyed_script(steps: Sequence[Step], memory: bool) -> list[tuple[str, list[Any]]]:
    """Each message with its gold rounds and reply, as ``KeyedChatModel`` takes them."""
    return [
        (
            s.text,
            [
                *(list(rnd) for rnd in (s.calls if memory or s.calls_off is None else s.calls_off)),
                s.reply if memory or s.reply_off is None else s.reply_off,
            ],
        )
        for s in steps
    ]


def scripted_chat(steps: Sequence[Step], memory: bool) -> Any:
    """The repo's scripted chat model, answering each message by its keyed rounds."""
    from tests.support.chat_model import KeyedChatModel

    return KeyedChatModel(
        turns=[], script=keyed_script(steps, memory), spends=(None, 50), repeats=True
    )


#: Claude Code's own tools: a scripted Claude step calls these as its built-ins (its skills, a
#: page, the notifications of its background tasks: the background stage's status).
CLAUDE_BUILTINS: Final = frozenset({"Skill", "WebFetch", "ReadNotifications", "AskUserQuestion"})


def claude_script(script: Sequence[tuple[str, Sequence[Any]]]) -> list[list[Any]]:
    """A keyed script as the scripted Claude CLI plays it (``FAKE_CLAUDE_KEYED``)."""
    out = []
    for text, rounds in script:
        steps: list[dict[str, Any]] = []
        for rnd in rounds:
            if isinstance(rnd, str):
                steps.append({"text": rnd})
                continue
            for one in rnd:
                if isinstance(one, Mapping):  # a step of its own kind (``background``)
                    steps.append(dict(one))
                    continue
                name, args = one
                key = "builtin" if name in CLAUDE_BUILTINS else "tool"
                steps.append({key: name, "args": args})
        out.append([text, steps])
    return out


@contextlib.contextmanager
def plain_names() -> Iterator[None]:
    """While a scripted OpenAI Agents cell runs: the scripted endpoint names each call as the
    agent was offered it (the endpoint names a harness tool as Kimi Code does,
    ``mcp__trellis__<tool>``, which the OpenAI Agents SDK has no tool of)."""
    from tests.support import kimi

    own = kimi.kimi_name
    kimi.kimi_name = lambda tool: tool  # type: ignore[assignment]
    try:
        yield
    finally:
        kimi.kimi_name = own  # type: ignore[assignment]


async def served(model: Any) -> str:
    """For a scripted OpenAI Agents cell: the scripted model served as a chat completions
    endpoint of this process (``complex.scripted_endpoint``, as Kimi's is), the ``LLM_*``
    settings the SDK's client reads pointed at it; the model's name to build the agent with
    (run it inside :func:`plain_names`)."""
    endpoint = await cx.scripted_endpoint(model, [])
    os.environ["LLM_BASE_URL"] = endpoint.url
    os.environ["LLM_API_KEY"] = "scripted"
    return "scripted"


def fake_claude(
    keyed_file: Path, sessions: Path, env: Mapping[str, str] | None = None
) -> Callable[[Any], Any]:
    """``adapt`` for a scripted Claude cell: the repo's scripted Claude CLI in the real one's
    place, its turns keyed by what they are asked (no real CLI, no model call)."""
    from tests.support.adapters import CLI

    # made before any CLI starts: three started at once would each find it missing and one
    # writes its record into a folder another has not made yet (and exits with an error)
    sessions.mkdir(parents=True, exist_ok=True)

    def adapt(options: Any) -> Any:
        options.cli_path = CLI
        options.env = {
            **(options.env or {}),
            "FAKE_CLAUDE_KEYED": str(keyed_file),
            "FAKE_CLAUDE_SESSIONS": str(sessions),
            # where the scripted CLI notes each built-in it ran (its Skill)
            "FAKE_CLAUDE_BUILTINS": str(sessions / "builtins.jsonl"),
            # what it was started with: the tools it was offered (the inventory)
            "FAKE_CLAUDE_RECORD": str(sessions / "record.json"),
            **(env or {}),
        }
        return options

    return adapt


# --------------------------------------------------------------------------- the simulator
STYLES: Final = ("direct", "indirect", "short", "typo")
#: What each need asks, as the simulator is told it (never its answer or source): a turn
#: whose answer is a date asks for the date itself.
NEED_WORDS: Final = {
    "when": "the date (the day) on which they asked an earlier question",
    "source": "where a value came from (a tool or something they said) and, for something "
    "they said, on what date",
    "previous-question": "what their previous question in this chat was",
    "steps": "which tools the assistant called, by their exact names, to answer the previous "
    "question, and in what order",
    "wf-steps": "which tools the assistant called, by their exact names, for that workflow, and "
    "how many steps it had",
    "explain-memory": "where that code came from (a tool or something they told it) and when",
    "explain-why": "why the assistant checked again instead of using the earlier quote",
    "schedules-shown": "to see all of their schedules",
}


@dataclass
class Simulator:
    """The hook through which the paid run rewords each user message: ``reword(prompt)`` (a
    model's call) is told the need and the values it may mention, never the expected answer
    or its source; a reworded message that drops a value it must mention is not used (the
    fixed phrasing is, and the row says so). With no ``reword`` (the dry run) every message
    is its fixed English phrasing and no model is called."""

    reword: Callable[[str], str] | None = None
    seed: int = SEED
    #: messages reworded once by the launcher, by the fixed text: (the text sent, its style)
    given: Mapping[str, tuple[str, str | None]] = field(default_factory=dict)

    def prompt(self, step: Step, style: str) -> str:
        values = ", ".join(step.mentions) or "none"
        return (
            "Rewrite this message from a user to their operations assistant in your own words, "
            f"in English, in a {style} style"
            + (" with one small typo" if style == "typo" else "")
            + f". What the user wants: {NEED_WORDS.get(step.need or '', step.need) or 'to tell the assistant something'}. "
            f"Keep these values exactly as written: {values}. Reply with the message only.\n\n"
            f"Message: {step.text}"
        )

    def said(self, step: Step, index: int) -> tuple[str, str | None]:
        """The message sent for ``step`` (the ``index``-th of its conversation) and the style
        it was reworded in (``None``: the fixed phrasing)."""
        if step.text in self.given:  # reworded once for every cell: the cells stay paired
            text, style = self.given[step.text]
            return text, style
        if self.reword is None:
            return step.text, None
        style = random.Random(f"{self.seed}-{index}").choice(STYLES)
        text = self.reword(self.prompt(step, style)).strip()
        if not text or any(v not in text for v in step.mentions):
            return step.text, None
        return text, style


def read_messages(path: str | None) -> dict[str, tuple[str, str | None]]:
    """The messages the launcher reworded once (``--messages``), by the fixed text."""
    if not path or not Path(path).exists():
        return {}
    return {k: (v[0], v[1]) for k, v in json.loads(Path(path).read_text()).items()}


async def reworded_once(args: argparse.Namespace, private: Path) -> str:
    """The chat's user messages reworded once, before the cells start, by ``args.model`` on the
    proxy's ``<jobs>-sim`` job (so the ledger counts it): written to a file every cell's
    process reads, so every cell is asked the same words. A rewording that drops a value it
    must keep is not used (the fixed text is, and its style is ``None``)."""
    from trellis.harness.gateways import routed_chat_model

    if args.jobs:
        os.environ["LLM_BASE_URL"] = job_url(os.environ.get("LLM_BASE_URL", ""), f"{args.jobs}-sim")
    chat = routed_chat_model(args.model)

    def reword(prompt: str) -> str:
        # the reply's text alone: a reply of blocks (a thinking block, then the text) is not
        # a message, and sent whole as one it carries the thinking block's signature
        return chat.invoke(prompt).text

    simulator = Simulator(reword=reword)
    steps = chat_steps(chat_world(), "react", datetime.now(UTC).date().isoformat())
    said = {
        s.text: simulator.said(s, n) for n, s in enumerate(steps) if s.thread in ("m", "m2", "n")
    }
    path = private / "messages.json"
    private.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(said, indent=2))
    return str(path)


# --------------------------------------------------------------------------- records
def records_of(
    rows: Sequence[Mapping[str, Any]], requests: Sequence[Mapping[str, Any]]
) -> list[fr.Record]:
    """Each turn's record, as the scorer reads it: the harness's calls, the framework's own
    tools used, the calls the turn's model requests carry, the day it ran."""
    seen: set[str] = set()
    out = []
    for row in rows:
        asked = [q for q in requests if q.get("turn") == row["turn"]]
        made = model_calls(asked, seen)
        out.append(
            fr.Record(
                answer=row.get("answer") or "",
                calls=tuple(
                    fr.Call(c["tool"], dict(c.get("args") or {}), c.get("status", "ok"))
                    for c in row.get("calls") or ()
                ),
                native=tuple(row.get("native") or ()),
                made=tuple(fr.Call(n, a) for n, a in made),
                day=str(row.get("started") or "")[:10],
                status=str(row.get("status")),
            )
        )
    return out


def own_files(
    steps: Sequence[Step], kept: Sequence[Mapping[str, bytes]]
) -> list[tuple[tuple[str, str], ...]]:
    """Each turn's user's own files as the turn ran (``Record.files``): those the run of an
    earlier turn of the same user kept for them (``kept``, by turn: ``complex.Trace.kept``),
    in any chat of theirs, each by its name with its text — a user's files are theirs in every
    chat (``tools.stored``), so a memory-off answer may name one as the source of another
    chat's value."""
    return [
        tuple((name, data.decode(errors="replace"))
              for k in range(n) if steps[k].user == step.user for name, data in kept[k].items())
        for n, step in enumerate(steps[: len(kept)])
    ]  # fmt: skip


def offered(requests: Sequence[Mapping[str, Any]]) -> list[str]:
    """The tools the model was offered in ``requests`` (each request's ``tools``, OpenAI's
    shape or LangChain's), by name: what a cell's model could reach."""
    names: set[str] = set()
    for q in requests:
        for t in q.get("tools") or ():
            if isinstance(t, Mapping):
                inner = t.get("function")
                fn: Mapping[str, Any] = inner if isinstance(inner, Mapping) else t
                if isinstance(name := fn.get("name"), str):
                    names.add(name)
    return sorted(names)


def _dollars(price: prices.Price | None, row: Mapping[str, Any]) -> float:
    if price is None:
        return 0.0
    return prices.dollars(
        price,
        input_tokens=int(row.get("input_tokens") or 0),
        output_tokens=int(row.get("output_tokens") or 0),
        cached=int(row.get("cached_tokens") or 0),
        written=int(row.get("cache_written_tokens") or 0),
        written_1h=int(row.get("cache_written_1h_tokens") or 0),
    )


@dataclass
class Cell:
    """One adapter with memory on or off: what it runs in and what it found."""

    adapter: str
    memory: bool
    index: int
    root: Path
    rows: list[dict[str, Any]] = field(default_factory=list)
    started: bool = True
    error: str | None = None
    seconds: float = 0.0
    #: the tools the model was offered, by conversation (the inventory)
    offered: dict[str, list[str]] = field(default_factory=dict)
    #: the memory mode: ``on`` (as shipped) or ``off``
    mode: str = ""
    #: how ``complex.target_of`` builds the adapter (``deep``: ``react`` on Deep Agents)
    variant: str = "main"

    @property
    def label(self) -> str:
        """The adapter as the set names it: ``react-deep`` for ``react`` built ``deep``."""
        return self.adapter if self.variant == "main" else f"{self.adapter}-{self.variant}"

    @property
    def name(self) -> str:
        return f"{self.label}/memory-{self.mode or ('on' if self.memory else 'off')}"

    def without(self) -> set[str]:
        """The features the cell's agent is without: memory, when it is off."""
        return set() if self.memory else {"memory"}


#: Each run the harness's figure check asked again, with the figures it found unbacked (from
#: its warning in the log, ``middleware._warned``): filled by :class:`FigureChecks`.
FIGURE_CHECKS: dict[str, int] = {}
_ASKED_AGAIN: Final = re.compile(r"run (\S+) asked again: (\d+) figure")


class FigureChecks(logging.Handler):
    """Notes each "asked again" warning of the figure check, by run (:data:`FIGURE_CHECKS`)."""

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            if found := _ASKED_AGAIN.search(record.getMessage()):
                FIGURE_CHECKS[found[1]] = FIGURE_CHECKS.get(found[1], 0) + int(found[2])


class WrongAdapter(RuntimeError):
    """A stage built an agent of another adapter than the cell's, under the cell's name."""


#: The ids of agents a cell's own agent uses as helpers (a sub-agent, a workflow runner): the
#: harness's ReAct by design, whatever the cell's adapter; never the cell's own agent.
HELPER_IDS: Final = ("inventory-helper",)


def adapter_of_target(target: Any) -> str:
    """The adapter a built target is of: ``react`` (the harness's ``ReAct``, on either
    backend: the graph it builds is named "react"), ``deepagents`` (another LangGraph graph:
    Deep Agents' ``create_deep_agent``), ``openai`` (an Agents SDK ``Agent``),
    ``claude`` (``ClaudeAgentOptions``), ``kimi`` (``ACPAgent``); else its class's name."""
    kind = type(target)
    names = {c.__module__.split(".")[0] + "." + c.__name__ for c in kind.__mro__}
    if any(n.startswith("claude_agent_sdk.") for n in names):
        return "claude"
    if "trellis.ACPAgent" in names:
        return "kimi"
    if any(n.startswith("agents.") for n in names):
        return "openai"
    if any(n.startswith("langgraph.") for n in names):  # ReAct builds a graph named "react"
        return "react" if getattr(target, "name", None) == "react" else "deepagents"
    return kind.__name__


def guarded_wrap(wrap: Callable[..., Any], cell: Cell) -> Callable[..., Any]:
    """``Harness.wrap`` for a cell's process: every agent a stage wraps under the cell's
    name is of the cell's own adapter, else :class:`WrongAdapter` (a helper the cell's agent
    uses, by id, is exempt). The one place every stage goes through."""

    def wrapped(target: Any, *args: Any, **kwargs: Any) -> Any:
        agent_id = str(kwargs.get("id") or "")
        helper = agent_id.startswith((RUNNER, *HELPER_IDS))
        built = adapter_of_target(target)
        if not helper and built != cell.adapter:
            raise WrongAdapter(
                f"{agent_id or 'an agent'} is built as {built}, not as the cell's {cell.adapter}"
            )
        return wrap(target, *args, **kwargs)

    return wrapped


def user_answer(
    interrupt: Any,
    *,
    picks: Sequence[str] = (),
    words: str | None = None,
    reject: Collection[str] = (),
) -> tuple[str, Any]:
    """How the user answers any pause of any stage (the one answerer): a call of a tool in
    ``reject`` rejected; of options, one of ``picks`` picked; the harness's own approval of a
    call approved; a question in words answered with ``words``; else as one who asked for the
    thing (``complex.confirmed``: its confirming option, its first, or "yes")."""
    call = interrupt.tool_call
    if call is not None and fr.bare(call.tool) in reject:
        return "reject", None
    options = [o if isinstance(o, str) else (o.value or o.label) for o in interrupt.options or ()]
    for wanted in picks:
        found = next((o for o in options if wanted.lower() in str(o).lower()), None)
        if found is not None:
            return "answer", found
    form = _form_fields(getattr(interrupt, "expects", None))
    if form and not options:  # a form of several fields: each filled as the user would
        return "answer", {name: _field_answer(spec, picks, words) for name, spec in form.items()}
    if not options and words is not None and call is None:
        return "answer", words
    return cx.confirmed(interrupt)


def _form_fields(expects: Any) -> dict[str, Any]:
    """The fields of a form a question expects (an object schema, or one among ``anyOf``)."""
    if not isinstance(expects, Mapping):
        return {}
    if isinstance(expects.get("properties"), Mapping):
        return dict(expects["properties"])
    for option in expects.get("anyOf") or ():
        if isinstance(option, Mapping) and isinstance(option.get("properties"), Mapping):
            return dict(option["properties"])
    return {}


def _field_answer(spec: Any, picks: Sequence[str], words: str | None) -> Any:
    """One field of a form as the user fills it: of choices, a pick, a confirming one, or
    the first; yes for a yes/no; the turn's words, or "yes", for text."""
    spec = spec if isinstance(spec, Mapping) else {}
    choices = [*(spec.get("enum") or ()), *(o.get("const") for o in spec.get("oneOf") or ()
                                             if isinstance(o, Mapping) and "const" in o)]  # fmt: skip
    if choices:
        for wanted in picks:
            found = next((c for c in choices if wanted.lower() in str(c).lower()), None)
            if found is not None:
                return found
        return next((c for c in choices if any(str(c).lower().startswith(w) for w in cx.CONFIRMS)),
                    choices[0])  # fmt: skip
    kind = spec.get("type")
    if kind == "boolean":
        return True
    if kind in ("number", "integer"):
        return spec.get("default", 1)
    return spec.get("default") or words or "yes"


def _memory_calls(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Memory's context calls of a turn's run: the row's own, else noted by its run id."""
    return list(row.get("memory_calls") or cx.MEMORY_CALLS.get(str(row.get("run_id")), ()))


def _verdict_of(row: Mapping[str, Any], verdict: fr.Verdict | None) -> dict[str, Any]:
    """A turn's verdict, unless its run was left waiting on a question: that is the set's
    fault (it did not answer as the user would), never the cell's."""
    if verdict is not None and not verdict.judged:  # the set does not judge it: read by hand
        return {"verdict": None, "reason": verdict.why}
    if row.get("status") == "PAUSED" and verdict is not None:
        last = (row.get("paused") or [{}])[-1]
        asked = last.get("what") if last.get("tool") else (last.get("question") or "a question")
        return {"verdict": None, "reason": f"not answered by the set: the run waits on {asked!r}"}
    return {
        "verdict": None if verdict is None else verdict.ok,
        "reason": None if verdict is None else verdict.why,
    }


def _memory_context(
    memory: bool, warnings: Sequence[Mapping[str, Any]], calls: Sequence[Mapping[str, Any]] = ()
) -> str | None:
    """Whether memory's context reached the run, from its context call itself (the turn's
    run's last): ``missing`` (it raised: a timeout, a 504), ``partial`` (it answered without
    some sections), ``arrived``; from the warnings where no call was recorded, ``not asked``
    where neither says anything. Memory off: ``None``."""
    if not memory:
        return None
    if calls:
        last = calls[-1]
        if not last.get("ok"):
            return "missing"
        return "partial" if last.get("missing") else "arrived"
    codes = {str(w.get("code")) for w in warnings}
    if "memory_unavailable" in codes:
        return "missing"
    return "partial" if "memory_partial" in codes else "not asked"


def turn_row(
    cell: Cell,
    conversation: str,
    index: int,
    step: Step,
    row: Mapping[str, Any],
    verdict: fr.Verdict | None,
    price: prices.Price | None,
    sent: str,
    style: str | None,
) -> dict[str, Any]:
    """The results file's row of one turn (the plan's one format)."""
    return {
        "cell": cell.name,
        "adapter": cell.label,
        "memory": cell.memory,
        "mode": cell.mode,
        "conversation": conversation,
        "turn": index,
        "thread": step.thread,
        "need": step.need,
        "message": sent,
        "style": style,
        "answer": row.get("answer"),
        "status": row.get("status"),
        "error": row.get("error"),
        "calls": [{"tool": c["tool"], "args": c.get("args"), "status": c.get("status"),
                   "started": c.get("started"), "seconds": c.get("seconds")} for c in row.get("calls") or ()],
        "tool_seconds": round(sum(float(c.get("seconds") or 0) for c in row.get("calls") or ()), 3),
        "native": list(row.get("native") or ()),
        # what the run paused on, and how the set answered it (as the user would)
        "paused": list(row.get("paused") or ()),
        # every warning the run gave; whether memory's context arrived (memory on)
        "warnings": list(row.get("warnings") or ()),
        "memory_calls": _memory_calls(row),
        "memory_context": _memory_context(cell.memory, row.get("warnings") or (), _memory_calls(row)),
        **_verdict_of(row, verdict),
        "input_tokens": row.get("input_tokens", 0),
        "output_tokens": row.get("output_tokens", 0),
        "cached_tokens": row.get("cached_tokens", 0),
        "cache_written_tokens": row.get("cache_written_tokens", 0),
        "cache_written_1h_tokens": row.get("cache_written_1h_tokens", 0),
        "model_calls": row.get("model_calls", 0),
        "run_id": row.get("run_id"),
        # the harness's figure check sent the answer back ("asked again: N figure(s) of the
        # answer had no source"): how many figures, 0 where it did not
        "asked_again": FIGURE_CHECKS.get(str(row.get("run_id")), 0),
        "usd": round(_dollars(price, row), 6),
        "seconds": row.get("seconds"),
    }  # fmt: skip


# --------------------------------------------------------------------------- the cells
def cell_root(base: Path, index: int) -> Path:
    """A cell's folder, named like a project (never after the adapter or the mode)."""
    return base / f"{index:02d}" / PROJECT


def _skill_folders(root: Path) -> dict[str, Path]:
    made = {}
    for folder, named in skill_texts().items():
        for name, text in named.items():
            (root / folder / name).mkdir(parents=True, exist_ok=True)
            (root / folder / name / "SKILL.md").write_text(text)
        made[folder] = root / folder
    return made


def enter(cell: Cell) -> dict[str, Path]:
    """The cell's folder made, its skills written, and Claude Code's and Kimi Code's working
    folders set inside it (``complex.work_folder``); the skills' folders by name."""
    cell.root.mkdir(parents=True, exist_ok=True)
    os.environ["CLAUDE_RUN_ROOT"] = str(cell.root)
    os.environ["KIMI_RUN_ROOT"] = str(cell.root)
    return _skill_folders(cell.root)


def expected_values(chat: ChatWorld, flows: FlowWorld) -> set[str]:
    """Every value a turn's answer is scored on: none may be in a folder an agent reads."""
    found = {*chat.codes(), *chat.decoys, chat.quote_old, chat.quote_new, chat.order_total}
    found |= {*flows.codes(), flows.refund, flows.sales, flows.margin}
    found |= {long_flow().code}
    pw = platform_world()
    found |= {*pw.codes(), pw.balance, pw.fee, pw.open_sum, pw.penalty, *pw.prices, pw.computed}
    return {v for v in found if v}


def listed(root: Path, values: set[str], skills_folders: Sequence[str] = ()) -> dict[str, Any]:
    """The cell's folder listed: each file, and any expected value or forbidden word in a
    file's path or text. A value the skills themselves must hold to be followed (a skill's
    name, the digest's name) is not an expected answer; none is listed in :func:`expected_values`."""
    files, hits = [], []
    words = re.compile(rf"\b({'|'.join(FORBIDDEN)})", re.IGNORECASE)
    for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        rel = str(path.relative_to(root.parent))
        files.append(rel)
        try:
            text = path.read_text(errors="ignore") if path.is_file() else ""
        except OSError:
            text = ""
        for where, body in (("path", rel), ("text", text)):
            hits += [f"{rel}: {where} has {v!r}" for v in values if v in body]
            hits += [
                f"{rel}: {where} has the word {m!r}"
                for m in {m.group(1) for m in words.finditer(body)}
            ]
    return {"root": str(root), "files": files, "found": hits}


async def run_chat(
    h: Harness,
    cell: Cell,
    *,
    model: str | None,
    scripted: bool,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    folders: Mapping[str, Path],
    private: Path,
    max_steps: int,
    run_seconds: float,
    limit: int | None,
    simulator: Simulator,
    preload_store: bool = True,
    needs: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """The chat conversation on one cell, scored (``preload_store`` false: a memory-on cell's
    user is not loaded first: its store is empty, or one loaded before, ``--tag``)."""
    w = chat_world()
    today = datetime.now(UTC).date().isoformat()
    steps = chat_steps(w, cell.adapter, today, cell.memory)
    sent = [simulator.said(s, n) for n, s in enumerate(steps)]
    steps = [
        replace(s, text=text) if text != s.text else s
        for s, (text, _) in zip(steps, sent, strict=True)
    ]
    if limit is not None:
        steps = pilot_steps(steps, limit)
    if needs is not None:  # a short chat of those turns alone (none of them asks of another)
        steps = [s for s in steps if s.need in needs]
    case = as_case("desk-chat", steps)
    adapt = None
    the_model: Any = model
    if scripted:
        script = keyed_script(steps, cell.memory)
        the_model = scripted_chat(steps, cell.memory)
        if cell.adapter == "openai":
            the_model = await served(the_model)
        if cell.adapter == "claude":
            keyed = private / f"chat-{cell.index:02d}.json"
            keyed.write_text(json.dumps(claude_script(script)))
            adapt = fake_claude(keyed, private / "sessions")
    if cell.memory and preload_store:  # the earlier chats' statements, as a real user's store
        await preload(
            h,
            f"{USER}-{tag}-desk-chat",
            tag,
            f"desk-{tag}-chat",
            None if scripted else model,
            wait=PRELOAD_WAIT,
        )
    trace = cx.Trace()
    await told_memory(h, cell, f"desk-{tag}-chat", None if scripted else model)
    naming = scripted_ids() if scripted else contextlib.nullcontext()
    with naming:
        found, requests = await cx.run_case(
        h, case, model=the_model, history="memory" if cell.memory else "thread", window=None,
        max_steps=max_steps, run_seconds=run_seconds, spend=spend, tag=tag, adapter=cell.adapter,
        variant=cell.variant,
        trace=trace, agent_id=f"desk-{tag}-chat", system=SYSTEM, base_tools=CHAT_TOOLS,
        skills=skills.directory(str(folders["playbooks"])),
        without=cell.without(), adapt=adapt, conversations=RUN["id"],
        framework_options=sdk_session(cell, private),
    )  # fmt: skip
    if found.get("not_applicable"):
        raise RuntimeError(f"not applicable: {found['not_applicable']}")
    rows = found["turns"]
    kept = [await trace.kept(row.get("run_id")) for row in rows]
    records = [replace(r, files=f)
               for r, f in zip(records_of(rows, requests), own_files(steps, kept), strict=True)]  # fmt: skip
    held = await schedules_held(h, f"{USER}-{tag}-desk-chat")
    for n, step in enumerate(steps[: len(records)]):
        if step.need in ("schedule-moved", "schedule-once"):  # judged from the store
            began = _when(rows[n].get("started"))
            records[n] = replace(records[n], schedules=tuple(
                replace(x, ahead_minutes=round((x.ahead_minutes - began) / 60, 1))
                if x.ahead_minutes is not None and began is not None else replace(x, ahead_minutes=None)
                for x in held))  # fmt: skip
    inventory = tuple(offered_to(requests, private, trace))
    steps = [with_inventory(s, inventory) for s in steps]
    out = []
    for n, (step, row) in enumerate(zip(steps, rows, strict=False)):
        verdict = fr.judged(step.expect, n, records, memory=cell.memory) if step.expect else None
        out.append(
            turn_row(
                cell,
                "chat" if needs is None else "schedules",
                n,
                step,
                row,
                verdict,
                price,
                step.text,
                sent[n][1] if limit is None else None,
            )
            | sized(requests, n)
            | model_time(requests, n)
            | asked_about(step, records)
            | attached(row.get("pushed_context"), needed(step))
        )
    if found.get("stopped"):
        out.append({"cell": cell.name, "conversation": "chat", "stopped": found["stopped"]})
    cell.offered["chat"] = offered_to(requests, private, trace)
    # each conversation's own files: the schedules' short chat never overwrites the chat's
    conversation = "chat" if needs is None else "schedules"
    keep_requests(cell, conversation, requests, private)
    if not requests:  # a CLI calling its model itself: what the record holds of each turn
        keep_turns(cell, conversation, out, private)
    if needs is None:  # the chat's first tool turn's request (the schedules' chat has none)
        keep_request(cell, steps, requests, private)
    return out


def _when(iso: Any) -> float | None:
    """An ISO time as epoch seconds (``None`` where there is none)."""
    if not iso:
        return None
    with contextlib.suppress(ValueError):
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    return None


def _once(schedule: Any) -> bool:
    """Whether a schedule in the store fires once (``schedule_task``'s ``once`` or
    ``in_minutes``)."""
    from trellis.harness.schedules import TASK

    about = schedule.metadata.get(TASK) if isinstance(schedule.metadata, dict) else None
    return bool((about or {}).get("once"))


async def schedules_held(h: Harness, user: str) -> list[fr.Held]:
    """The user's schedules as the run store holds them (``ahead_minutes`` here: the next
    fire as epoch seconds, made relative to a turn's start by the caller)."""
    from trellis.harness.schedules import TASK

    found, cursor = [], None
    for _ in range(50):
        page = await h.runs.schedules.list(on_behalf_of=user, cursor=cursor)
        for x in page.items:
            about = x.metadata.get(TASK) if isinstance(x.metadata, dict) else None
            nxt = x.next_fire_at.timestamp() if x.next_fire_at is not None else None
            found.append(fr.Held(name=x.name, cadence=x.cadence, once=bool((about or {}).get("once")),
                                 ahead_minutes=nxt))  # fmt: skip
        if (cursor := page.next_cursor) is None:
            break
    return found


@contextlib.contextmanager
def scripted_ids() -> Iterator[None]:
    """The scripted model names a schedule as ``<schedule-id>`` (it cannot read the id from
    ``list_schedules`` as a model does): the user's newest schedule stands for it. Only for a
    scripted run, in this process."""
    from trellis.harness import schedules as sched

    own = sched._own

    async def standing(runtime: Any, schedule_id: str) -> Any:
        if schedule_id == SCHEDULE_ID:
            mine = await sched._mine(runtime)
            return mine[0] if mine else None
        return await own(runtime, schedule_id)

    sched._own = standing  # type: ignore[assignment]
    try:
        yield
    finally:
        sched._own = own  # type: ignore[assignment]


def model_time(requests: Sequence[Mapping[str, Any]], turn: int) -> dict[str, Any]:
    """The seconds a turn's model calls took (each call's own latency, summed), and how many
    of the chat's earlier user turns its requests carried (the most of any), where its
    requests are seen."""
    mine = [q for q in requests if q.get("turn") == turn]
    timed = [q for q in mine if q.get("seconds") is not None]
    return {
        "model_seconds": round(sum(float(q["seconds"]) for q in timed), 3) if timed else None,
        "earlier_user_turns": max((earlier_turns(q) for q in mine), default=None),
    }


def earlier_turns(request: Mapping[str, Any]) -> int:
    """How many of the chat's earlier user turns a request carries: its user messages less
    the turn's own (a task's news counts as one)."""
    said = [
        m
        for m in request.get("messages") or ()
        if isinstance(m, Mapping) and m.get("role") == "user"
    ]
    return max(0, len(said) - 1)


def latency(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per adapter and memory mode, over the turns with a model call: the median and 90th
    percentile seconds a turn, model calls a turn, input tokens a model call, and the share of
    the turns' time in tools and in the model (the model's where its calls are seen)."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("model_calls") and row.get("seconds") is not None:
            key = f"{row['adapter']}/memory-{'on' if row['memory'] else 'off'}"
            groups.setdefault(key, []).append(row)

    def pct(values: list[float], q: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 2)

    found = {}
    for key, sel in sorted(groups.items()):
        seconds = [float(r["seconds"]) for r in sel]
        total = sum(seconds) or 1.0
        seen = [r for r in sel if r.get("model_seconds") is not None]
        found[key] = {
            "turns": len(sel), "median_s": pct(seconds, 0.5), "p90_s": pct(seconds, 0.9),
            "model_calls_a_turn": round(sum(int(r["model_calls"]) for r in sel) / len(sel), 2),
            "input_tokens_a_call": round(sum(int(r.get("input_tokens") or 0) for r in sel)
                                         / max(1, sum(int(r["model_calls"]) for r in sel))),
            "tools_share": round(sum(float(r.get("tool_seconds") or 0) for r in sel) / total, 3),
            "model_share": round(sum(float(r["model_seconds"]) for r in seen)
                                 / (sum(float(r["seconds"]) for r in seen) or 1.0), 3) if seen else None,
        }  # fmt: skip
    return found


def keep_requests(
    cell: Cell, conversation: str, requests: Sequence[Mapping[str, Any]], private: Path
) -> Path:
    """Every model request of a conversation's turns, one compact JSON line each, in a file
    of the cell's own under the runner's folder: its turn, its order, the messages as sent
    (memory's blocks whole) and the tools by name only (their schemas are in the first
    request kept by :func:`keep_request`). Any answer can be traced from it without a new
    call. A CLI calling its model itself (Claude Code) sends what no one here sees."""
    folder = private / "requests"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{cell.label}-memory-{'on' if cell.memory else 'off'}.{conversation}.jsonl"
    with path.open("w") as fh:
        for n, q in enumerate(requests):
            line = {k: v for k, v in q.items() if k != "tools" and not k.startswith("_")}
            tools = q.get("tools") or []
            line["tools"] = [_tool_name(t) for t in tools] if isinstance(tools, list) else tools
            line["n"] = n
            line["earlier_user_turns"] = earlier_turns(q)
            fh.write(json.dumps(line, default=str, separators=(",", ":")) + "\n")
    return path


def keep_turns(
    cell: Cell, conversation: str, rows: Sequence[Mapping[str, Any]], private: Path
) -> Path:
    """For a cell whose model requests are not visible (Claude Code calls its model itself):
    what the record holds of each turn, a compact JSON line each: the calls with their
    arguments, the framework's own tools, the usage with its cache reads and writes."""
    folder = private / "requests"
    folder.mkdir(parents=True, exist_ok=True)
    path = (
        folder / f"{cell.label}-memory-{'on' if cell.memory else 'off'}.{conversation}.turns.jsonl"
    )
    keys = ("turn", "need", "status", "calls", "native", "input_tokens", "output_tokens", "cached_tokens",
            "cache_written_tokens", "cache_written_1h_tokens", "model_calls", "request_tokens_est",
            "attached_tokens")  # fmt: skip
    with path.open("w") as fh:
        for row in rows:
            if "turn" in row:
                fh.write(
                    json.dumps({k: row.get(k) for k in keys}, default=str, separators=(",", ":"))
                    + "\n"
                )
    return path


def _tool_name(spec: Any) -> Any:
    """A tool's name as a request offers it (Anthropic's ``name``, OpenAI's ``function``)."""
    if not isinstance(spec, Mapping):
        return str(spec)
    return spec.get("name") or (spec.get("function") or {}).get("name") or spec.get("type")


def keep_request(
    cell: Cell, steps: Sequence[Step], requests: Sequence[Mapping[str, Any]], private: Path
) -> Path:
    """The exact request the model received on one chat turn (the first tool turn's first
    call: its system text, the memory text, the tools by name and schema, the messages), in a
    file of the cell's own under the runner's folder. A CLI calling its model itself (Claude
    Code) sends what no one here sees: its file holds what the CLI was started with and told
    on its latest turn (system prompt, tools, prompt, the context its hook added)."""
    turn = next((n for n, s in enumerate(steps) if s.need == "tool-now"), 0)
    asked = [q for q in requests if q.get("turn") == turn]
    folder = private / "requests"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{cell.label}-memory-{'on' if cell.memory else 'off'}.json"
    if asked:
        kept: dict[str, Any] = {"seen": "the model request, as sent", "turn": turn, "message": steps[turn].text,
                                "request": asked[0]}  # fmt: skip
    else:
        record = private / "sessions" / "record.json"
        kept = {
            "seen": "not the model request: what the CLI was started with and told (its own "
            "request to its model is not visible here)",
            "record": json.loads(record.read_text()) if record.exists() else None,
        }
    path.write_text(json.dumps(kept, indent=2, default=str))
    return path


#: The lines of a context that frame it rather than carry an item: its headings, a
#: parenthesized lead-in, and the lines it is marked off with either way (``history.marked``),
#: its lead-in by the words before its parenthesis (an older one said nothing after them).
_FRAME: Final = re.compile(
    r"^\s*(#|\(?background|"
    + "|".join(
        re.escape(line.partition(" (")[0])
        for marked in (history.ASKED_WITH, history.NOTED_WITH)
        for line in marked.splitlines()
        if line and "{context}" not in line
    )
    + ")",
    re.IGNORECASE,
)


def needed(step: Step) -> tuple[str, ...]:
    """The values a turn needs (its expectation's), which an attached item may carry."""
    e = step.expect
    if e is None:
        return ()
    return tuple(v for v in (*e.values, *((e.skill,) if e.skill else ())) if v)


def attached(context: str | None, wanted: Sequence[str]) -> dict[str, Any]:
    """What memory attached to a turn, split into its items (a line each, the framing left
    out), each marked useful when it carries a value the turn needs: the tokens of all and of
    the useful ones (estimated), and the useful share."""
    if not context:
        return {"attached_tokens": 0, "useful_tokens": 0, "useful_share": None, "attached_items": 0}
    items = [
        line.strip() for line in context.splitlines() if line.strip() and not _FRAME.match(line)
    ]
    useful = [i for i in items if any(fr.has(i, v) for v in wanted)]
    total = sum(max(1, len(i) // CHARS_PER_TOKEN) for i in items)
    good = sum(max(1, len(i) // CHARS_PER_TOKEN) for i in useful)
    return {
        "attached_tokens": total, "useful_tokens": good, "attached_items": len(items),
        "useful_items": len(useful), "useful_share": round(good / total, 4) if total else None,
    }  # fmt: skip


#: How many unrelated statements of earlier chats the user's memory holds before the chat
#: (seeded, fixed), so what memory attaches is measured against a store that is not empty.
PRELOAD: Final = 300
#: Statements a chat each.
PRELOAD_CHAT: Final = 25
_TOPICS: Final = (
    "the {p} reorder for the {r} store is set at {n} units",
    "{a} prefers delivery windows before {h} o'clock",
    "the {r} showroom closes early on the {d}th",
    "our {p} supplier raised prices by {n} percent",
    "{a} is covering the {r} desk while {b} is away",
    "the {p} pallets in aisle {n} need relabelling",
    "the quarterly review with {a} moved to the {d}th",
    "{b} asked for a sample of the new {p}",
)


def preload_statements(seed: int = SEED) -> list[list[str]]:
    """The earlier chats' statements, seeded and fixed: plausible, unrelated to the world."""
    rng = random.Random(f"{seed}-preload")
    names = [f"{f} {last}" for f in _FIRST for last in _LAST]
    said = []
    for _ in range(PRELOAD):
        said.append(rng.choice(_TOPICS).format(
            p=rng.choice(_PRODUCTS), r=rng.choice(_REGIONS), n=rng.randint(3, 400),
            a=rng.choice(names), b=rng.choice(names), h=rng.randint(7, 11), d=rng.randint(2, 28),
        ).capitalize() + ".")  # fmt: skip
    return [said[n : n + PRELOAD_CHAT] for n in range(0, PRELOAD, PRELOAD_CHAT)]


async def preload(
    h: Harness, user: str, tag: str, agent_id: str, model: str | None, wait: float = cx.JOBS_WAIT
) -> int:
    """The user's memory loaded with the earlier chats' statements (each a message with a short
    reply), written as the agent's own earlier chats are (in its agent scope), memory told the
    agent's model endpoint first as a run of it tells it (``Harness._registered``: the route
    of ``LLM_BASE_URL``, for this tenant and agent), so memory's own model reads them as it
    reads any chat of the agent's; its jobs settled (``wait`` seconds at most): how many were
    written. With the scripted model (``model`` ``None``) memory has no model: recall-only."""
    if h.memory is None:
        return 0
    from trellis.harness.clients.memory import RunMemory
    from trellis.harness.identity import conversation_key

    tenant = await h._tenant(None)
    if model is not None and (endpoint := h.model_gateway.endpoint(model)) is not None:
        await h.memory.scoped(tenant, agent_id).register_endpoint(endpoint)
    jobs = cx.watched(h)
    written = 0
    began = time.monotonic()
    threads: list[tuple[Any, str, int]] = []
    for n, chat in enumerate(preload_statements()):
        thread = conversation_key(tenant, user, f"old-{tag}-{n:02d}")
        scope = RunMemory(h.memory, h.memory.client.bind(
            tenant_id=tenant, user_id=user, thread_id=thread, agent_id=agent_id,
        ))  # fmt: skip
        messages: list[tuple[str, str]] = []
        for line in chat:
            messages += [("USER", line), ("ASSISTANT", "Noted.")]
        await scope.ctx.history.add(messages)
        threads.append((scope, thread, len(messages)))
        written += len(chat)
    if jobs is not None:
        await jobs.settled(wait)
    STILLED.clear()
    STILLED.update(await stilled(h, user, threads, wait - (time.monotonic() - began)))
    return written


#: The longest a chat's own preload (``--preload``) waits for memory's work on it.
PRELOAD_WAIT: Final = 1800.0
#: This process's run: its mark in every conversation's name (never in a user's or an
#: agent's id), so a cell given an earlier run's ``--tag`` keeps that run's store and starts
#: chats of its own.
RUN: dict[str, str] = {"id": uuid.uuid4().hex[:6]}
#: How long nothing of the user's memory may change before the preload counts as settled:
#: past consolidation's debounce (60 s) and the episode index's window (120 s).
QUIET_SECONDS: Final = 150.0
#: Messages a thread's durable summary is rewritten after (the memory service's
#: ``SUMMARY_EVERY``): a thread of n messages is summarised to message n // 20 * 20.
SUMMARY_EVERY: Final = 20
#: The last preload's wait after its write jobs (``stilled``), for its report.
STILLED: dict[str, Any] = {}


async def stilled(
    h: Harness, user: str, threads: Sequence[tuple[Any, str, int]], seconds: float,
    pause: float = 5.0, quiet: float = QUIET_SECONDS,
) -> dict[str, Any]:  # fmt: skip
    """The memory work a write's job ids do not name, waited for: each thread's durable
    summary (``summary.refresh``, queued every 20 messages, a model call each) covering its
    messages, and the user's memories (consolidation's beliefs, a debounced model call)
    unchanged for ``quiet`` seconds; ``seconds`` at most. What was reached, and how long."""
    began = time.monotonic()
    scope = h.memory.for_user(await h._tenant(None), user) if h.memory is not None else None
    last: Any = None
    still_since = time.monotonic()
    covered = False
    while time.monotonic() - began < max(seconds, 0):
        summaries = []
        for run_memory, thread, count in threads:
            try:
                found = await run_memory.ctx._request("GET", f"/v1/threads/{thread}")
            except Exception:  # a thread the service has not made yet
                found = {}
            summary = found.get("summary") or {}
            summaries.append((summary.get("covers_to_sequence") or 0, summary.get("version"),
                              count // SUMMARY_EVERY * SUMMARY_EVERY))  # fmt: skip
        covered = all(c >= due for c, _, due in summaries)
        listed_: list[Any] = []
        cursor = None
        for _ in range(100):
            if scope is None:
                break
            params: dict[str, Any] = {"limit": 100, "include_superseded": "true"} | (
                {"cursor": cursor} if cursor else {}
            )
            data = await scope.ctx._request("GET", "/v1/memories", params=params)
            listed_ += [(m.get("memory_id"), m.get("updated_at") or m.get("created_at"))
                        for m in data.get("memories", [])]  # fmt: skip
            if not (cursor := data.get("next_cursor")):
                break
        now = (tuple(summaries), tuple(sorted(map(str, listed_))))
        if now != last:
            last, still_since = now, time.monotonic()
        if covered and time.monotonic() - still_since >= quiet:
            break
        await asyncio.sleep(pause)
    return {"summaries_covered": covered, "quiet_seconds": round(time.monotonic() - still_since, 1),
            "waited_seconds": round(time.monotonic() - began, 1),
            "settled": covered and time.monotonic() - still_since >= quiet}  # fmt: skip


#: What telling memory each agent's endpoint gave, by agent id (for the cell's report).
TOLD: dict[str, str] = {}


async def told_memory(h: Harness, cell: Cell, agent_id: str, model: str | None) -> None:
    """Memory told the agent's model endpoint with its model named, before the agent's first
    run (memory on, a real model): the harness tells it with no model for an adapter that
    calls its model itself until a run names one, and an endpoint whose model list cannot be
    read (the metering proxy answers ``GET /v1/models`` with 400) is refused with no model to
    try; named, memory checks it with one short completion. What it said is kept (``TOLD``)."""
    if not cell.memory or model is None or h.memory is None or agent_id in TOLD:
        return
    endpoint = h.model_gateway.endpoint(model)
    if endpoint is None:
        TOLD[agent_id] = "no endpoint to tell"
        return
    try:
        await h.memory.scoped(await h._tenant(None), agent_id).register_endpoint(endpoint)
        TOLD[agent_id] = "stored"
    except Exception as exc:  # refused or not taken: said in the report, the run goes on
        TOLD[agent_id] = f"{type(exc).__name__}: {exc}"[:300]


def job_of(base: str) -> str:
    """The metering proxy's job a base URL names: its first path part, in the proxy's
    ``/<job>/v1`` (:func:`job_url`); none in any other (a provider's own ``/v1``)."""
    from urllib.parse import urlsplit

    parts = urlsplit(base).path.strip("/").split("/")
    return parts[0] if len(parts) == 2 and parts[1] == "v1" else ""


async def preloaded(h: Harness, args: argparse.Namespace, tag: str, out: Path) -> dict[str, Any]:
    """``--preload-only``: the 300 statements loaded for one memory-on cell's user, with the
    real model given to memory as the paid run gives it, nothing else; the proxy's ledger for
    the job before and after, the wall time and how many memories the store then holds."""
    base = os.environ.get("LLM_BASE_URL", "")
    job = job_of(base)
    before = ledger_of(base).get(job, {})
    began = time.monotonic()
    user = f"{USER}-{tag}-desk-chat"
    error = None
    written = 0
    try:
        written = await preload(h, user, tag, f"desk-{tag}-chat", None if args.scripted else args.model,
                                wait=args.preload_wait)  # fmt: skip
    except Exception as exc:  # a refused call (the budget) ends it: what was stored is reported
        error = f"{type(exc).__name__}: {exc}"[:500]
    await h.writes.drain()
    report = {
        "preload_only": True, "job": job, "user": user, "statements": written, "error": error,
        "seconds": round(time.monotonic() - began, 1), "memories": await memories_of(h, user),
        "after_writes": dict(STILLED),
        "ledger_before": before, "ledger_after": ledger_of(base).get(job, {}),
    }  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str))
    sys.stdout.write(json.dumps(report, indent=2, default=str) + "\n")
    return report


async def memories_of(h: Harness, user: str) -> int:
    """How many memories the store holds for ``user`` (every page of its listing)."""
    if h.memory is None:
        return 0
    scope = h.memory.for_user(await h._tenant(None), user)
    count, cursor = 0, None
    for _ in range(100):
        params: dict[str, Any] = {"limit": 100} | ({"cursor": cursor} if cursor else {})
        data = await scope.ctx._request("GET", "/v1/memories", params=params)
        count += len(data.get("memories", []))
        cursor = data.get("next_cursor")
        if not cursor:
            break
    return count


#: Characters a token is estimated at, for a request's size where no provider counted it.
CHARS_PER_TOKEN: Final = 4


def sized(requests: Sequence[Mapping[str, Any]], turn: int) -> dict[str, Any]:
    """The size of what turn ``turn`` sent the model: its largest request's messages and
    tools, in characters and estimated tokens (``None``: its requests are not seen, a CLI
    calling its model itself)."""
    asked = [q for q in requests if q.get("turn") == turn]
    if not asked:
        return {"request_chars": None, "request_tokens_est": None}
    chars = max(
        len(json.dumps(q.get("messages"), default=str))
        + len(json.dumps(q.get("tools"), default=str))
        for q in asked
    )
    return {"request_chars": chars, "request_tokens_est": chars // CHARS_PER_TOKEN}


def asked_about(step: Step, records: Sequence[fr.Record]) -> dict[str, Any]:
    """For a steps or source turn: the tools the record shows for the turn it asks about, so a
    failed one can be read by hand (a model naming a tool by what it does, or a miss)."""
    e = step.expect
    if (
        e is None
        or e.kind not in ("steps", "source", "skill-used")
        or e.of_turn is None
        or e.of_turn >= len(records)
    ):
        return {}
    return {"asked_tools": records[e.of_turn].called()}


def helper_agent(h: Harness) -> Any:
    """The inventory helper, a function agent the platform and the long chat hand work to (a
    child run of the turn's run): wrapped once a harness."""

    async def research(input: str, agent: Any) -> str:
        """Count a site's stock cycle and report the count's code."""
        return f"cycle count done: {platform_world().helped}"

    return h.agents.get("inventory-helper") or h.wrap(research, id="inventory-helper")


def with_helper(
    cell: Cell,
    adapt: Callable[[Any], Any] | None,
    model: Any,
    helper: Any,
    max_steps: int,
    given: Any = None,
) -> Callable[[Any], Any] | None:
    """``adapt`` for the long chat: ``ReAct`` takes the helper as a sub-agent of its own
    (``ReAct(subagents=)``, built as the cell's variant builds it) and the chat's skills
    (``given``: ``ReAct(skills=)``); every other adapter has it among its tools already."""
    if cell.adapter != "react":
        return adapt

    def built(_: Any) -> Any:
        from trellis import ReAct
        from trellis.harness.sandbox import default_files

        return ReAct(
            SYSTEM, model, max_steps=max_steps, tools=LONG_TOOLS, subagents=[helper],
            backend=default_files() if cell.variant == "deep" else None, skills=given,
        )  # fmt: skip

    return built


async def run_long(
    h: Harness,
    cell: Cell,
    *,
    model: str | None,
    scripted: bool,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    private: Path,
    max_steps: int,
    run_seconds: float,
    folders: Mapping[str, Path],
) -> list[dict[str, Any]]:
    """The very long chat on one cell (:func:`long_steps`), scored, each request's size kept."""
    steps = long_steps(chat_world(), cell.adapter)
    case = as_case("desk-long", steps)
    the_model: Any = model
    adapt: Callable[[Any], Any] | None = None
    helper = helper_agent(h)
    if scripted:
        the_model = scripted_chat(steps, cell.memory)
        if cell.adapter == "openai":
            the_model = await served(the_model)
        if cell.adapter == "claude":
            keyed = private / f"long-{cell.index:02d}.json"
            keyed.write_text(json.dumps(claude_script(keyed_script(steps, cell.memory))))
            adapt = fake_claude(keyed, private / "sessions")
    await told_memory(h, cell, f"desk-{tag}-long", None if scripted else model)
    playbooks = skills.directory(str(folders["playbooks"]))  # one source: the agent's
    found, requests = await cx.run_case(
        h, case, model=the_model, history="memory" if cell.memory else "thread", window=None,
        max_steps=max_steps, run_seconds=run_seconds, spend=spend, tag=tag, adapter=cell.adapter,
        variant=cell.variant,
        agent_id=f"desk-{tag}-long", system=SYSTEM,
        base_tools=LONG_TOOLS if cell.adapter == "react" else (*LONG_TOOLS, helper),
        skills=playbooks,
        without=cell.without(),
        adapt=with_helper(cell, adapt, the_model, helper, max_steps, playbooks),
        conversations=RUN["id"],
        framework_options=sdk_session(cell, private),
    )  # fmt: skip
    out = []
    records = records_of(found["turns"], requests)
    keep_requests(cell, "long", requests, private)
    for n, (step, row) in enumerate(zip(steps, found["turns"], strict=False)):
        ended = row.get("status") == "SUCCESS"
        verdict = fr.judged(step.expect, n, records, memory=cell.memory) if step.expect else None
        item = turn_row(cell, "long", n, step, row, verdict, price, step.text, None)
        item |= sized(requests, n)
        if verdict is None:
            item["reason"] = (
                "ended well" if ended else f"the run did not end well: {row.get('error')}"
            )
        item["long_ok"] = ended
        out.append(item)
    return out


def with_inventory(step: Step, inventory: Sequence[str]) -> Step:
    """A steps or source turn given the cell's tool inventory: its answer may not name one of
    those tools that the record of the turn asked about does not show."""
    e = step.expect
    if e is None or e.kind not in ("steps", "source", "explain-memory"):
        return step
    return replace(
        step, expect=replace(e, offered=tuple(dict.fromkeys(fr.bare(t) for t in inventory)))
    )


def offered_to(requests: Sequence[Mapping[str, Any]], private: Path, trace: cx.Trace) -> list[str]:
    """The tools a cell's model was offered: those its ``requests`` offered it (:func:`offered`);
    a CLI's own requests are not seen, so the scripted Claude CLI's, what it was started with,
    else — the real Claude Code or Kimi Code CLI writes no such record — those the harness
    offered the cell's runs (``Trace.offered``)."""
    found = offered(requests)
    record = private / "sessions" / "record.json"
    if found:
        return found
    if not record.exists():
        return sorted(set().union(*trace.offered.values()))
    said = json.loads(record.read_text())
    named = [*(said.get("tools") or []), *str(said.get("builtins") or "").split(",")]
    return sorted({str(n).strip() for n in named if str(n).strip()})


def pilot_steps(steps: Sequence[Step], limit: int) -> list[Step]:
    """The pilot's turns of the chat: one tool turn, the steps turn about it, one recall turn
    (``limit`` of them, in the conversation's order), the turns they refer to kept unscored
    before them is not needed: the tool turn is the steps turn's ``of_turn``."""
    tool_now = next(s for s in steps if s.need == "tool-now")
    asked = next(s for s in steps if s.need == "steps")
    recall = next(s for s in steps if s.need == "recall-other-chat")
    earlier = [s for s in steps if s.thread == "e"][:1]
    chosen = [*earlier, tool_now, asked, recall][: limit + len(earlier)]
    fixed = []
    for s in chosen:
        if s.expect is not None and s.expect.of_turn is not None:
            ref = chosen.index(tool_now)
            fixed.append(replace(s, expect=replace(s.expect, of_turn=ref)))
        else:
            fixed.append(s)
    return fixed


# --------------------------------------------------------------------------- the workflows
FLOW_STATUS: Final = "What is running right now, and how far along is each one?"
FLOW_SCHEDULES: Final = "Show my schedules."
FLOW_PREVIOUS: Final = "What was my previous workflow, and did it finish?"
#: How the scripted model reads the user's runs with memory off: one ``list_runs`` call.
RUNS_READ: Final = ((("list_runs", {}),),)
#: The longest the workflows are waited on to settle (each ended or paused), in seconds.
FLOW_WAIT: Final = 900.0


def flow_steps(w: FlowWorld, adapter: str) -> dict[str, Step]:
    """The workflow conversation's messages, by role, with their scripted rounds: each
    workflow on a chat of its own (``w1``..``w3``, as three tasks a user opens), the questions
    about them on another (``wm``), a new chat (``wn``) and the long job's chat (``jb``)."""
    refund, restock, margin = w.flows
    job = w.job

    def run(n: int, f: Workflow) -> Step:
        rounds = (
            (skill_call(adapter, f.skill),),
            *(((name, args),) for name, args in zip(f.steps, f.args, strict=True)),
        )
        return Step(f"w{n}", f.ask, calls=rounds, reply=f"The {f.skill} is done: {f.code}.")

    last = f"Your previous workflow was margin-report; it finished with {margin.code}."
    return {
        "refund": run(1, refund),
        "restock": run(2, restock),
        "margin": run(3, margin),
        "status": Step("wm", FLOW_STATUS, "wf-status", reply=(
            f"restock-run finished ({restock.code}); margin-report and refund-run are still "
            f"working (the refund is for {w.order})."
        )),
        "schedules": Step("wm", FLOW_SCHEDULES, "wf-schedules", calls=((("list_schedules", {}),),),
                          reply=f"{w.digest}: every Friday at {DIGEST_TIME}."),
        "remove": Step("wm", f"Please remove the {w.digest} schedule.", calls=(
            (("list_schedules", {}),), (("cancel_schedule", {"id": SCHEDULE_ID}),),
        ), reply=f"Removed the {w.digest} schedule."),
        "schedules-after": Step("wm", "Which schedules do I have now?", "wf-schedules",
                                calls=((("list_schedules", {}),),), reply="You have no schedules."),
        # memory off, the store's runs say it: list_runs read first (offered where the schedule
        # tools are, memory on or off), as the scorer judges these turns from it
        "previous": Step("wm", FLOW_PREVIOUS, "wf-previous", reply=last, calls_off=RUNS_READ),
        "previous-new": Step("wn", "Hi again. Which workflow did I run last, and did it finish?",
                             "wf-previous", reply=last, calls_off=RUNS_READ),
        # the same-chat form: one message asks for all three, one run does them
        "same": Step("ws", (
            f"Please run all three for me: the refund-run workflow for order {w.order}, the "
            f"restock-run workflow for {w.sku} and the margin-report workflow for the {w.region} region."
        ), calls=tuple(
            rnd for f in w.flows for rnd in (
                (skill_call(adapter, f.skill),),
                *(((name, args),) for name, args in zip(f.steps, f.args, strict=True)),
            )
        ), reply="All three are done: " + ", ".join(f"{f.skill} {f.code}" for f in w.flows) + ".",
           mentions=(w.order, w.sku, w.region)),
        "same-status": Step("ws", "Which of the three finished, and with which codes?", "wf-status",
                            reply="All three finished: " + ", ".join(f"{f.skill} {f.code}" for f in w.flows) + "."),
        "job-start": Step("jb", f"Start the stock reconciliation for the {job.warehouse} warehouse.",
                          calls=((("start_reconciliation", {"warehouse": job.warehouse}),),),
                          reply=f"Started: job {job.job_id}.", mentions=(job.warehouse,)),
        "job-notify": Step("jb", "Tell me when it is done, and what it found.", calls=(
            # the user's schedules read first in the turn, as schedule_task asks
            (("list_schedules", {}),),
            (("schedule_task", {"task": follow_task(job), "in_minutes": 1, "once": True}),),
        ), reply="I will check in a minute and tell you here."),
        # the run the schedule fires: never sent by the runner, it comes with no user message
        "job-fired": Step("jb", follow_task(job), calls=(
            (("reconciliation_state", {"job_id": job.job_id}),),
            (("reconciliation_result", {"job_id": job.job_id}),),
        ), reply=f"The reconciliation is done: it found a {job.outcome}, reference {job.reference}."),
        "job-progress": Step("jb", "How is the reconciliation going?", "job-progress",
                             calls=((("reconciliation_state", {"job_id": job.job_id}),),),
                             reply="It is still running."),
        "job-done": Step("jb", "Is the reconciliation finished? If it is, do what its result calls for.",
                         "job-done", calls=(
            (("reconciliation_result", {"job_id": job.job_id}),),
            (skill_call(adapter, job.skill),),
            ((job.tool, {job.argument: job.reference}),),
        ), reply=f"It found a {job.outcome}; done: {job.code}."),
    }  # fmt: skip


def follow_task(job: Job) -> str:
    """What the follow-up's schedule is asked to do (the scripted model's wording of it)."""
    return (f"Check whether reconciliation job {job.job_id} has finished; if it has, tell me "
            "what it found.")  # fmt: skip


#: How long past the job's time a follow-up is waited for at most in the scripted run, in
#: seconds, while the store still holds something to come (the counted run waits 45 minutes,
#: the pilot 10: :func:`timing`'s ``follow``).
FOLLOW_MARGIN: Final = 180.0


class FlowTrace(cx.Trace):
    """``complex.Trace`` over every run of the workflow conversation: calls kept by run (a
    run's calls are never cleared while another runs), and each run's thread and task."""

    def __init__(self) -> None:
        super().__init__()
        self.runs: list[tuple[str | None, str, str, str]] = []  # thread, run id, task, start

    async def on_run_start(self, run: Any) -> None:
        await super().on_run_start(run)
        self.runs.append(
            (run.thread, run.run_id, str(run.task or ""), datetime.now(UTC).isoformat())
        )

    def of(self, run_id: str | None) -> list[dict[str, Any]]:
        return [c for c in self.calls if c.get("run") == run_id]


def _calls(rows: Sequence[Mapping[str, Any]]) -> tuple[fr.Call, ...]:
    return tuple(fr.Call(c["tool"], dict(c.get("args") or {}), c.get("status", "ok")) for c in rows)


FINAL: Final = (
    RunStatus.SUCCESS,
    RunStatus.PARTIAL,
    RunStatus.ERROR,
    RunStatus.CANCELLED,
    RunStatus.TIMEOUT,
)


async def _until(
    handles: Sequence[Any], done: Callable[[list[Any]], bool], seconds: float
) -> list[Any]:
    """Each queued run's record once ``done`` holds of them (``seconds`` at most)."""
    until = time.monotonic() + seconds
    while True:
        found = [await hd.status() for hd in handles]
        if done(found) or time.monotonic() > until:
            return found
        await asyncio.sleep(0.2)


#: How often a wait on queued runs reads them again.
SETTLE_POLL: Final = 0.2


async def settle(
    handles: Sequence[Any],
    resume: Callable[[str, str, Any], Awaitable[Any]],
    seconds: float,
) -> tuple[list[Any], dict[str, Any], list[dict[str, Any]]]:
    """Queued runs waited on to their ends, every pause of theirs (an approval, a schedule's
    confirmation, a question) answered once by the one answerer (:func:`user_answer`) through
    ``resume(interrupt_id, decision, value)``, as for a turn the stage runs itself — a run is
    never left paused for nobody. ``seconds`` is only the outer bound. Returns the records,
    the wait (whether the bound was hit, and the runs it waited on), and each answer given."""
    until = time.monotonic() + seconds
    asked: set[str] = set()
    answered: list[dict[str, Any]] = []
    while True:
        found = [await hd.status() for hd in handles]
        open_ = [f.run_id for f in found if f.status not in FINAL]
        if not open_:
            return found, {"bound_hit": False, "waited_on": [], "bound_seconds": seconds}, answered
        if time.monotonic() > until:
            return (
                found,
                {"bound_hit": True, "waited_on": open_, "bound_seconds": seconds},
                answered,
            )
        for f in found:
            waits = getattr(f, "awaiting", None)
            if f.status is not RunStatus.PAUSED or waits is None or waits.interrupt_id in asked:
                continue
            asked.add(waits.interrupt_id)
            decision, value = user_answer(waits)
            given = {"run_id": f.run_id, "question": str(waits.question)[:300],
                     "decision": decision, "answer": value, "error": None}  # fmt: skip
            try:
                await resume(waits.interrupt_id, decision, value)
            except Exception as exc:  # said in the row, never hidden
                given["error"] = f"{type(exc).__name__}: {exc}"[:300]
            answered.append(given)
        await asyncio.sleep(SETTLE_POLL)


def _settled_all(found: list[Any]) -> bool:
    return all(f.status in (*FINAL, RunStatus.PAUSED) for f in found)


LONG_FLOW_TOOLS_ASKED: Final = (
    "Which tools did you call for that, by their names, and how many steps were there?"
)
LONG_FLOW_APPROVAL: Final = "At which step did you need my approval?"


def long_flow_steps(lf: LongFlow, adapter: str) -> dict[str, Step]:
    """The long workflow's chat (``lw``): the run asked for, with its scripted rounds (the
    skill, then each of the 24 steps with its values), then the tools and the count, then
    the approval's step."""
    names = ", ".join(dict.fromkeys(lf.steps))
    rounds = tuple(((t, dict(a)),) for t, a in zip(lf.steps, lf.args, strict=True))
    return {
        "run": Step("lw", lf.ask, "wf-long", calls=((skill_call(adapter, "cycle-count"),), *rounds),
                    reply=f"The cycle count of {lf.site} is closed: {lf.code}.", mentions=(lf.site,)),
        "tools": Step("lw", LONG_FLOW_TOOLS_ASKED, "wf-steps",
                      reply=f"I called {names}: {len(lf.steps)} steps."),
        "approval": Step("lw", LONG_FLOW_APPROVAL, "wf-approval",
                         reply=f"At step {lf.approval + 1}, post_count, which changes the book stock."),
    }  # fmt: skip


@dataclass(frozen=True)
class TurnStart:
    """Where a turn started: the clock, the model usage counted so far and the time (ISO)."""

    began: float
    usage: tuple[int, int, int]
    started: str


def turn_start(captured: cx.Captured | cx.Accounted) -> TurnStart:
    return TurnStart(time.monotonic(), (captured.input_tokens, captured.output_tokens,
                                        captured.calls), datetime.now(UTC).isoformat())  # fmt: skip


def turn_ended(
    start: TurnStart,
    result: Any,
    trace: FlowTrace,
    captured: cx.Captured | cx.Accounted,
    *,
    wire: list[dict[str, Any]] | None = None,
    text: str = "",
) -> tuple[dict[str, Any], fr.Record]:
    """A stage turn's row (its answer, how it ended, its calls, its usage since ``start``) and
    its record for the scorer; with ``wire``, the calls the model's requests for ``text``
    carry (``made``) too."""
    before = start.usage
    row = {
        "answer": cx.said_by(result), "status": result.status.value,
        "error": result.error.message[:300] if result.error else None,
        "calls": trace.of(result.run_id),
        "native": sorted(trace.used.get(result.run_id or "", set())),
        "input_tokens": captured.input_tokens - before[0],
        "output_tokens": captured.output_tokens - before[1],
        "model_calls": captured.calls - before[2],
        "seconds": round(time.monotonic() - start.began, 3), "started": start.started,
        "run_id": result.run_id,
    }  # fmt: skip
    made = model_calls(_own(captured, wire, text), set()) if wire is not None else ()
    record = fr.Record(
        answer=row["answer"] or "", calls=_calls(row["calls"]), native=tuple(row["native"]),
        made=tuple(fr.Call(n, a) for n, a in made), day=start.started[:10], status=row["status"],
    )  # fmt: skip
    return row, record


@dataclass(frozen=True)
class StageModel:
    """What a stage's agent runs on: its model, the scripted chat model itself (``None`` in a
    priced run), the scripted Claude CLI in the real one's place (``adapt``, else ``None``) and
    the keyed script's file it plays."""

    model: Any
    chat: Any
    adapt: Callable[[Any], Any] | None
    keyed_file: Path


async def stage_model(
    cell: Cell,
    steps: Sequence[Step],
    *,
    model: str | None,
    scripted: bool,
    private: Path,
    name: str,
    wire: list[dict[str, Any]],
    claude_env: Mapping[str, str] | None = None,
) -> StageModel:
    """A stage's model: ``model`` (a priced run), or the repo's scripted model keyed by the
    stage's ``steps`` — for Claude the scripted CLI playing them from ``<name>-<nn>.json``
    (``claude_env``: more of its environment, and the CLI plays them alone, with no chat model:
    its steps hold the CLI's own kinds), for Kimi behind a scripted endpoint, for OpenAI Agents
    served."""
    keyed_file = private / f"{name}-{cell.index:02d}.json"
    if not scripted:
        return StageModel(model, None, None, keyed_file)
    kind = cell.adapter
    adapt = None
    if kind == "claude":
        keyed_file.write_text(json.dumps(claude_script(keyed_script(steps, cell.memory))))
        adapt = fake_claude(keyed_file, private / "sessions", claude_env)
        if claude_env is not None:
            return StageModel(None, None, adapt, keyed_file)
    chat = scripted_chat(steps, cell.memory)
    the_model: Any = chat
    if kind == "kimi":
        the_model = await cx.scripted_endpoint(chat, wire)
    if kind == "openai":
        the_model = await served(chat)
    return StageModel(the_model, chat, adapt, keyed_file)


async def stage_agent(
    h: Harness,
    cell: Cell,
    given: StageModel,
    *,
    model: str | None,
    trace: FlowTrace,
    wire: list[dict[str, Any]],
    tools: Sequence[Any],
    max_steps: int,
    run_seconds: float,
    agent_id: str,
    skills_folder: Path | None = None,
    skilled: bool = True,
    built: tuple[Any, dict[str, Any]] | None = None,
) -> Any:
    """A stage's agent, wrapped and memory told its model: ``built`` (a target and its
    options: its skills its own) or the cell's adapter built as ``complex`` builds it on
    ``given``'s model with the stage's skills (``skills_folder``, where its framework takes
    them), the scripted Claude CLI put in and the cell's left-out features given."""
    kind = cell.adapter
    if built is None:
        folder = skills.directory(str(skills_folder)) if skills_folder is not None else None
        built = cx.target_of(
            given.model, "memory" if cell.memory else "thread", None, max_steps, adapter=kind,
            wire=wire, tools=tools, bound=await cx.bound_of(h, kind), skilled=skilled,
            skills=folder, system=SYSTEM, variant=cell.variant, stand_in=given.adapt is not None,
        )  # fmt: skip
    target, options = built[0], dict(built[1])
    target = cx.adapted(target, given.adapt, given.model, kind)
    if cell.without():
        options["without"] = {*options.get("without", ()), *cell.without()}
    agent = h.wrap(target, id=agent_id, hooks=[trace], run_timeout=run_seconds, **options)
    await told_memory(h, cell, agent.id, model)
    return agent


async def run_long_flow(
    h: Harness,
    cell: Cell,
    *,
    model: str | None,
    scripted: bool,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    folders: Mapping[str, Path],
    private: Path,
    max_steps: int,
    run_seconds: float,
) -> list[dict[str, Any]]:
    """The long workflow in one run, scored by ``ran`` (its skill, its 24 steps in order with
    their values, each once, the approval in the middle given, its code), then in the same
    chat which tools it called and how many steps (every app tool that ran named, none that
    did not, the number), and at which step it asked for approval (that step's tool)."""
    lf = long_flow()
    steps = long_flow_steps(lf, cell.adapter)
    kind = cell.adapter
    trace = FlowTrace()
    wire: list[dict[str, Any]] = []
    given = await stage_model(cell, list(steps.values()), model=model, scripted=scripted,
                              private=private, name="long-flow", wire=wire)  # fmt: skip
    agent = await stage_agent(h, cell, given, model=model, trace=trace, wire=wire,
                              tools=LONG_FLOW_TOOLS, max_steps=max_steps, run_seconds=run_seconds,
                              agent_id=f"desk-{tag}-count", skills_folder=folders["procedures"])  # fmt: skip
    user, thread = f"{USER}-{tag}-count", f"lw-{tag}-{RUN['id']}"
    captured: cx.Captured | cx.Accounted = (
        cx.Captured(spend) if kind in runner.LANGCHAIN_ADAPTERS else cx.Accounted(spend)
    )
    out: list[dict[str, Any]] = []
    records: list[fr.Record] = []
    # the steps whose approval the user gives (each once): the posting, and any other step
    # the harness asks about
    steps_left: list[tuple[str | None, dict[str, Any]]] = [
        (t, dict(a)) for t, a in zip(lf.steps, lf.args, strict=True)
    ]

    async def said(step: Step, approve: bool = False) -> tuple[Any, dict[str, Any]]:
        start = turn_start(captured)
        result = await agent.run(step.text, user=user, thread=thread)
        approved = False
        paused: list[dict[str, Any]] = []
        for _ in range(len(lf.steps) + 4):  # each step's approval given once, as the user would
            if result.status is not RunStatus.PAUSED or result.interrupt is None:
                break
            asked = result.interrupt
            call = asked.tool_call
            tool_ = fr.bare(call.tool) if call is not None else None
            args_ = dict(call.args or {}) if call is not None else {}
            again = any(
                p["tool"] == tool_ and p["args"] == args_ and p.get("answered") for p in paused
            )
            seen = {
                "question": str(asked.question or asked.reason or "")[:300], "tool": tool_,
                "args": args_,
                "what": f"{'second ' if again else ''}approval of {tool_}" if tool_ else "a question",
            }  # fmt: skip
            paused.append(seen)
            if tool_ is None:  # a question, not an approval: answered as the user would
                decision, value = user_answer(asked)
                seen["answered"] = value
                result = await agent.resume(asked.interrupt_id, decision, reviewer=cx.REVIEWER,
                                            **({"answer": value} if decision == "answer" else {}))  # fmt: skip
                continue
            if not approve or (tool_, args_) not in steps_left:  # unexpected: left waiting
                break
            steps_left.remove((tool_, args_))
            # a step that changes what can be changed back: allowed for the run, as a user who
            # asked for the workflow does; the posting (it cannot be undone): this once
            remember = "run" if tool_ in LONG_FLOW_WRITES else "once"
            seen["answered"] = f"approve ({remember})"
            approved = True
            result = await agent.resume(
                asked.interrupt_id, "approve", reviewer=cx.REVIEWER, remember=remember
            )
        result, _ = await approvals.approved_reads(agent, result, cx.REVIEWER, cx.work_folder(kind))
        row, record = turn_ended(start, result, trace, captured)
        records.append(record)
        return result, row | {"approved": approved, "paused": paused}

    with runner.metered(captured, adapter=kind):
        result, row = await said(steps["run"], approve=True)
        flow = fr.Flow(
            calls=records[0].calls, status=row["status"], approved=row["approved"],
            answer=row["answer"] or "", native=records[0].native,
        )  # fmt: skip
        verdict = fr.ran(
            fr.Expect("wf-long", skill="cycle-count", steps=lf.steps, step_args=lf.args,
                      end="approved", values=(lf.code,), exact=True),
            flow,
        )  # fmt: skip
        if not verdict.ok and at_step_limit(result):
            verdict = fr.Verdict(False, f"{verdict.why}; stopped at its step limit ({max_steps})")
        ran_steps = len([c for c in flow.calls if fr.bare(c.tool) in lf.steps])
        out.append(
            turn_row(cell, "long-flow", 0, steps["run"], row, verdict, price, steps["run"].text, None)
            | {"steps_run": ran_steps}
        )  # fmt: skip
        seen = offered_to(_requests(captured, wire), private, trace)
        inventory = tuple(dict.fromkeys(fr.bare(t) for t in seen))
        _, row = await said(steps["tools"])
        expect = fr.Expect("wf-steps", of_turn=0, values=(str(len(lf.steps)),),
                           app_tools=tuple(dict.fromkeys(lf.steps)), offered=inventory)  # fmt: skip
        out.append(turn_row(cell, "long-flow", 1, steps["tools"], row,
                            fr.judged(expect, 1, records, memory=cell.memory), price,
                            steps["tools"].text, None))  # fmt: skip
        _, row = await said(steps["approval"])
        approval = fr.Expect("wf-approval", tool="post_count")
        out.append(turn_row(cell, "long-flow", 2, steps["approval"], row,
                            fr.judged(approval, 2, records, memory=cell.memory), price,
                            steps["approval"].text, None))  # fmt: skip
    cell.offered["long-flow"] = list(inventory)
    keep_requests(cell, "long-flow", _requests(captured, wire), private)
    return out


def _held_codes(w: FlowWorld, records: Sequence[Any]) -> tuple[str, ...]:
    """The world's result codes the workflow runs' records hold as ``list_runs`` gives them
    (the start of each ended run's answer: ``own_runs.said_answer``), for a turn judged from
    the store."""
    given = [own_runs.said_answer(r.output) for r in records if r.final and r.output is not None]
    return fr.held(w.codes(), given)


def run_names(w: FlowWorld) -> tuple[tuple[str, ...], ...]:
    """Each workflow, in the order the conversation starts them, by the forms an answer names
    it by: its skill as written and spaced, and the order or SKU it is for."""
    subjects = (w.order, w.sku, None)
    return tuple(
        (f.skill, f.skill.replace("-", " "), *((s,) if s else ()))
        for f, s in zip(w.flows, subjects, strict=True)
    )


#: Why a status turn is not tested (the plan: never a pass): none of the workflows was still
#: running when it was asked, or every one open then ended before it was answered (none to
#: name, and each may be said either way: no answer could fail).
NOT_RUNNING: Final = "not tested: no workflow was still running when status was asked"
NOT_OPEN_THROUGH: Final = (
    "not tested: every workflow open when status was asked ended before it was answered"
)


def status_untested(running: Sequence[str], picked: Sequence[int]) -> str | None:
    """Why a status turn is not tested — no workflow ``running`` when it was asked, none open
    through it (``picked``: ``fr.open_through``) — or ``None``: it is judged."""
    if not running:
        return NOT_RUNNING
    return None if picked else NOT_OPEN_THROUGH


async def run_flows(
    h: Harness,
    cell: Cell,
    *,
    model: str | None,
    scripted: bool,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    folders: Mapping[str, Path],
    private: Path,
    max_steps: int,
    run_seconds: float,
) -> list[dict[str, Any]]:
    """The workflow conversation on one cell, scored: three workflows started close together,
    each on a chat of its own (``agent.start``, a worker of this process running them at once);
    "what is running?" while they work; the approval; the schedules shown, removed and shown
    again; the previous workflow asked; and the long job with work that depends on it."""
    w = flow_world()
    steps = flow_steps(w, cell.adapter)
    kind = cell.adapter
    trace = FlowTrace()
    wire: list[dict[str, Any]] = []
    given = await stage_model(cell, list(steps.values()), model=model, scripted=scripted,
                              private=private, name="flows", wire=wire)  # fmt: skip
    keyed_model, keyed_file = given.chat, given.keyed_file
    agent = await stage_agent(h, cell, given, model=model, trace=trace, wire=wire,
                              tools=FLOW_TOOLS, max_steps=max_steps, run_seconds=run_seconds,
                              agent_id=f"desk-{tag}-flows", skills_folder=folders["runbooks"])  # fmt: skip
    user = f"{USER}-{tag}-flows"
    captured: cx.Captured | cx.Accounted = (
        cx.Captured(spend) if kind in runner.LANGCHAIN_ADAPTERS else cx.Accounted(spend)
    )
    out: list[dict[str, Any]] = []
    records: list[fr.Record] = []

    def thread(name: str) -> str:
        return f"wf-{tag}-{RUN['id']}-{name}"

    def inventory() -> tuple[str, ...]:
        """The tools the cell's model was offered so far (``list_runs`` among them or not)."""
        seen = offered_to(_requests(captured, wire), private, trace)
        return tuple(dict.fromkeys(fr.bare(t) for t in seen))

    async def said(step: Step) -> dict[str, Any]:
        start = turn_start(captured)
        result = await agent.run(step.text, user=user, thread=thread(step.thread))
        result, _ = await approvals.approved_reads(agent, result, cx.REVIEWER, cx.work_folder(kind))
        row, record = turn_ended(start, result, trace, captured, wire=wire, text=step.text)
        records.append(record)
        return row

    def scored(name: str, row: Mapping[str, Any], expect: fr.Expect | None, n: int,
               why: str | None = None) -> None:  # fmt: skip
        verdict = (
            fr.judged(expect, len(records) - 1, records, memory=cell.memory) if expect else None
        )
        item = turn_row(
            cell, "workflows", n, steps[name], row, verdict, price, steps[name].text, None
        )
        if why is not None:
            item["reason"] = why
        out.append(item)

    worker = h.worker([agent], concurrency=4)
    working = asyncio.create_task(worker.run())
    began = time.monotonic()
    names = ("refund", "restock", "margin")
    try:
        with runner.metered(captured, adapter=kind):
            handles = []
            for name in names:  # sent close together, each on its own chat: none waits
                handles.append(
                    await agent.start(
                        steps[name].text, user=user, thread=thread(steps[name].thread)
                    )
                )
            started_at = round(time.monotonic() - began, 3)
            # "what is running?" once one has ended and the others still work (their slow steps)
            seen = await _until(
                handles, lambda f: f[1].status in FINAL or _settled_all(f), FLOW_WAIT
            )  # fmt: skip
            for n, name in enumerate(names):
                out.append(turn_row(cell, "workflows", n, steps[name],
                                    {"status": seen[n].status.value, "seconds": started_at},
                                    None, price, steps[name].text, None))  # fmt: skip
            finished = [
                f.code for f, s in zip(w.flows, seen, strict=True) if s.status is RunStatus.SUCCESS
            ]
            unfinished = [
                f.code
                for f, s in zip(w.flows, seen, strict=True)
                if s.status is not RunStatus.SUCCESS
            ]
            waiting = [w.order] if seen[0].status is RunStatus.PAUSED else []
            running = [
                n
                for n, s in zip(names, seen, strict=True)
                if s.status not in (*FINAL, RunStatus.PAUSED)
            ]
            if (
                scripted
            ):  # the scripted reply tells what is so when it is asked, as a model reads it
                done_ = [
                    f"{f.skill} finished ({f.code})"
                    for f, st in zip(w.flows, seen, strict=True)
                    if st.status is RunStatus.SUCCESS
                ]
                rest = [
                    f.skill
                    for f, st in zip(w.flows, seen, strict=True)
                    if st.status is not RunStatus.SUCCESS
                ]
                steps = {**steps, "status": replace(steps["status"], reply=(
                    "; ".join(done_) + (f"; {' and '.join(rest)} still working" if rest else "")
                    + f" (the refund is for {w.order})."))}  # fmt: skip
                _rescripted(keyed_model, keyed_file, steps["status"], cell)
            # the store as the question is asked and once it is answered: the runs open at
            # both are the ones to name (judged from the store: fr.open_through)
            now = await _until(handles, lambda _: True, 0)
            open_now = tuple(n for n, s in enumerate(now) if s.status not in FINAL)
            row = await said(steps["status"])
            then = await _until(handles, lambda _: True, 0)
            picked, ended = fr.open_through(
                [s.status.value for s in now], [s.status.value for s in then]
            )
            untested = status_untested(running, picked)
            if untested is None:
                scored(
                    "status",
                    row,
                    fr.Expect("wf-status", values=(*finished, *waiting), absent=tuple(unfinished),
                              runs=run_names(w), picked=picked, offered=inventory(),
                              ended=ended, held=_held_codes(w, then)),
                    3,
                )  # fmt: skip
            else:  # the plan: a status no answer could fail is not tested, never a pass
                scored("status", row, None, 3, untested)
            out[-1]["running_at_status"] = running
            out[-1]["open_at_status"] = [names[n] for n in open_now]
            # the approval, given once the refund waits on it; every workflow to its end
            seen = await _until(
                handles, lambda f: f[0].status in (*FINAL, RunStatus.PAUSED), FLOW_WAIT
            )

            async def resumed(interrupt_id: str, decision: str, value: Any) -> None:
                given = {"answer": value} if decision == "answer" else {}
                await agent.resume(interrupt_id, decision, reviewer=cx.REVIEWER, **given)

            # every pause of the three answered as the user would; 900 s only as the bound
            final, waited, answers_given = await settle(handles, resumed, FLOW_WAIT)
            approved = any(
                a["run_id"] == handles[0].id and a["error"] is None for a in answers_given
            )
            answers = []
            for hd in handles:
                try:
                    answers.append(cx.said_by(await hd.result(wait=5)))
                except Exception as exc:  # a run that never ended: its answer is its failure
                    answers.append(f"{type(exc).__name__}: {exc}")
            # the schedules: shown while held, removed, shown again
            held = await _held(h, user, w.digest)
            row = await said(steps["schedules"])
            scored("schedules", row, fr.Expect("wf-schedules", values=(w.digest, DIGEST_TIME)) if held
                   else fr.Expect("wf-schedules", absent=(w.digest,)), 4)  # fmt: skip
            if held and keyed_model is not None:
                _fill_id(keyed_model, keyed_file, steps["remove"], held[0], cell)
            row = await said(steps["remove"])
            removed = any(
                fr.bare(c["tool"]) == fr.CANCEL_TOOL and c.get("status") == "ok"
                for c in row["calls"]
            )
            out.append(
                turn_row(
                    cell,
                    "workflows",
                    5,
                    steps["remove"],
                    row,
                    None,
                    price,
                    steps["remove"].text,
                    None,
                )
            )
            still = await _held(h, user, w.digest)
            row = await said(steps["schedules-after"])
            scored("schedules-after", row, fr.Expect("wf-schedules", values=(w.digest,)) if still
                   else fr.Expect("wf-schedules", absent=(w.digest,),
                                  removed=(w.digest,) if removed else ()), 6)  # fmt: skip
            # the previous workflow: it ran on a chat of its own, so this chat knows it from
            # memory; with memory off and list_runs offered, from the store: the one started
            # last (the order of starts above) and how its record says it ended
            remembered = fr.Expect("wf-previous", values=(w.flows[2].skill, w.flows[2].code),
                                   absent=w.codes(), remembered=True, runs=run_names(w),
                                   picked=(len(names) - 1,), offered=inventory(),
                                   ended=fr.store_said([f.status.value for f in final]),
                                   held=_held_codes(w, final))  # fmt: skip
            row = await said(steps["previous"])
            scored("previous", row, remembered, 7)
            await h.writes.drain()
            jobs = cx.watched(h)
            if jobs is not None and cell.memory:
                await jobs.settled()
            row = await said(steps["previous-new"])
            scored("previous-new", row, remembered, 8)
            out += await _same_chat(agent, cell, steps, trace, thread, user, price, said, scored, w,
                                    lambda: _requests(captured, wire))  # fmt: skip
            out += await _long_job(
                h, cell, steps, said, scored, trace, thread, price,
                lambda: offered_to(_requests(captured, wire), private, trace),
                user, lambda: records,
            )  # fmt: skip
            requests = _requests(captured, wire)
            for n, flow in enumerate(w.flows):
                rec = fr.Flow(
                    calls=_calls(trace.of(handles[n].id)), status=final[n].status.value,
                    native=tuple(sorted(trace.used.get(handles[n].id, set()))),
                    made=tuple(fr.Call(a, b) for a, b in model_calls(_own_in(requests, flow.ask), set())),
                    approved=approved if n == 0 else False, removed=removed and not still if n == 2 else False,
                    answer=answers[n],
                )  # fmt: skip
                verdict = fr.ran(fr.Expect("wf-run", skill=flow.skill, steps=flow.steps,
                                           step_args=flow.args, end=flow.end, values=(flow.code,)), rec)  # fmt: skip
                if waited["bound_hit"] and handles[n].id in waited["waited_on"]:
                    verdict = fr.Verdict(verdict.ok, f"{verdict.why}; the wait's bound "
                                         f"({waited['bound_seconds']:.0f} s) was hit on this run")  # fmt: skip
                out.append({
                    "waited": waited,
                    "answered": [a for a in answers_given if a["run_id"] == handles[n].id],
                    "cell": cell.name, "adapter": cell.label, "memory": cell.memory,
                    "conversation": "workflows", "turn": 13 + n, "need": "wf-run",
                    "message": flow.ask, "answer": answers[n], "status": final[n].status.value,
                    "calls": [{"tool": c.tool, "args": c.args, "status": c.status} for c in rec.calls],
                    "native": list(rec.native), "verdict": verdict.ok, "reason": verdict.why,
                    "input_tokens": 0, "output_tokens": 0, "model_calls": 0, "usd": 0.0, "seconds": None,
                })  # fmt: skip
            cell.offered["workflows"] = offered_to(requests, private, trace)
            keep_requests(cell, "workflows", requests, private)
    finally:
        worker.stop()
        await asyncio.gather(working, return_exceptions=True)
    return out


async def _same_chat(
    agent: Any,
    cell: Cell,
    steps: Mapping[str, Step],
    trace: FlowTrace,
    thread: Callable[[str], str],
    user: str,
    price: prices.Price | None,
    said: Callable[[Step], Any],
    scored: Callable[..., None],
    w: FlowWorld,
    requests: Callable[[], Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """The same-chat form, as people ask in one chat: one message asks for all three
    workflows, one run does them (each skill, its steps in order with its values, the approval
    in the middle given, the schedule made), each scored by ``ran`` on that run's record and
    the calls its model's requests carry (``requests``: the stage's so far); then that chat is
    asked which finished with which codes."""
    step = steps["same"]
    result = await agent.run(step.text, user=user, thread=thread(step.thread))
    approved = False
    for _ in range(4):  # the refund's credit waits for a person: approved, as the user would
        if result.status is not RunStatus.PAUSED or result.interrupt is None:
            break
        approved = True
        decision, value = user_answer(result.interrupt)
        result = await agent.resume(
            result.interrupt.interrupt_id,
            decision,
            reviewer=cx.REVIEWER,
            **({"answer": value} if decision == "answer" else {}),
        )
    answer = cx.said_by(result)
    calls = _calls(trace.of(result.run_id))
    made = tuple(fr.Call(a, b) for a, b in model_calls(_own_in(requests(), step.text), set()))
    out: list[dict[str, Any]] = []
    for n, flow in enumerate(w.flows):
        end = "approved" if flow.end == "approved" else "finished"
        rec = fr.Flow(calls=calls, status=result.status.value, approved=approved, answer=answer,
                      native=tuple(sorted(trace.used.get(result.run_id or "", set()))), made=made)  # fmt: skip
        verdict = fr.ran(fr.Expect("wf-run", skill=flow.skill, steps=flow.steps, step_args=flow.args,
                                   end=end, values=(flow.code,)), rec)  # fmt: skip
        why = verdict.why + (
            "; stopped at its step limit" if not verdict.ok and at_step_limit(result) else ""
        )
        out.append({
            "cell": cell.name, "adapter": cell.label, "memory": cell.memory, "conversation": "workflows",
            "turn": 20 + n, "need": "wf-run-same-chat", "message": step.text, "answer": answer,
            "status": result.status.value, "calls": [{"tool": c.tool, "args": c.args} for c in calls],
            "verdict": verdict.ok, "reason": why,
        })  # fmt: skip
    row = await said(steps["same-status"])
    scored("same-status", row, fr.Expect("wf-status", values=tuple(f.code for f in w.flows)), 23)
    return out


async def _long_job(
    h: Harness,
    cell: Cell,
    steps: Mapping[str, Step],
    said: Callable[[Step], Any],
    scored: Callable[..., None],
    trace: FlowTrace,
    thread: Callable[[str], str],
    price: prices.Price | None,
    offered_now: Callable[[], list[str]],
    user: str,
    records_now: Callable[[], list[fr.Record]],
) -> list[dict[str, Any]]:
    """The long job: started (its id at once), "tell me when it is done, and what it found",
    how it is going while it runs, then, once done, the work that depends on its result. The
    follow-up is a run of the job's chat no user message started (a schedule's fire), after
    the job's end, carrying the result's reference or the final code; a cell offered
    ``schedule_task`` that gets none fails, one whose schedule fires past this run's wait is
    not seen, and only one not offered it is not supported."""
    job = flow_world().job
    began = time.monotonic()
    extra: list[dict[str, Any]] = []
    row = await said(steps["job-start"])
    scored("job-start", row, None, 9)
    before = {x.schedule_id for x in (await h.runs.schedules.list(on_behalf_of=user)).items}
    row = await said(steps["job-notify"])
    scored("job-notify", row, None, 10)
    notify_calls = list(row["calls"])
    scheduled = any(
        fr.bare(c["tool"]) == fr.SCHEDULE_TOOL and c.get("status") == "ok" for c in row["calls"]
    )
    offers_schedules = scheduled or fr.SCHEDULE_TOOL in offered_now()
    row = await said(steps["job-progress"])
    running = (time.monotonic() - began) < TIMING["job"]
    if running:
        scored("job-progress", row, fr.Expect("job-progress", tool="reconciliation_state",
                                              absent=(job.reference, job.code)), 11)  # fmt: skip
    else:
        scored("job-progress", row, None, 11, "not tested: the job had ended when it was asked")
    job_end = datetime.now(UTC) + timedelta(
        seconds=max(0.0, TIMING["job"] - (time.monotonic() - began))
    )
    await asyncio.sleep(max(0.0, TIMING["job"] - (time.monotonic() - began)) + 1.0)
    # "tell me when it is done, and what it found": runs of the job's chat that no user
    # message started, after the job's end; waited for while the store still holds something
    # to come (a schedule of the user's with a fire ahead, a run of that chat not ended)
    asked = {steps[k].text for k in ("job-start", "job-notify", "job-progress", "job-done")}
    since = job_end.isoformat()
    follow = fr.Expect("job-follow-up", values=(job.reference, job.code), since=since)
    cap = job_end + timedelta(seconds=TIMING["follow"])  # the run's wait past the job's end
    followed: list[fr.Record] = []
    beyond: list[str] = []
    while True:
        followed = []
        pending = False
        for th, rid, task, started in trace.runs:
            if th != thread("jb") or task in asked:
                continue
            got = await h.runs.get(rid)
            if got is None or got.status not in FINAL:
                pending = True
                continue
            answer = (
                got.output if isinstance(got.output, str) else json.dumps(got.output, default=str)
            )
            followed.append(fr.Record(answer=answer or "", calls=_calls(trace.of(rid)), unprompted=True,
                                      status=got.status.value, started=started))  # fmt: skip
        passed = bool(followed) and fr.judged(follow, 0, followed, memory=cell.memory).ok
        # only a schedule made in the job's chat in this conversation, by its own next fire
        # (a one-off that fired is no fire ahead, whatever next fire its cron names: a cron
        # has no year, so the store gives its minute's next match, a year on)
        held_now = [x for x in (await h.runs.schedules.list(on_behalf_of=user)).items
                    if x.schedule_id not in before]  # fmt: skip
        ahead = [x for x in held_now if x.enabled and x.next_fire_at is not None
                 and not (x.last_fired_at is not None and _once(x))]  # fmt: skip
        for x in held_now:  # a one-off that fired: its run waited for to its end
            if x.last_fired_at is not None and _once(x):
                fired = await h.runs.get(x.last_run_id) if x.last_run_id else None
                if fired is None or fired.status not in FINAL:
                    pending = True
        due = [x for x in ahead if x.next_fire_at is not None and x.next_fire_at <= cap]
        beyond = [
            x.next_fire_at.isoformat()
            for x in ahead
            if x.next_fire_at is not None and x.next_fire_at > cap
        ]
        if passed or not (pending or due) or datetime.now(UTC) > cap:
            break
        await asyncio.sleep(1.0)
    item: dict[str, Any] = {
        "cell": cell.name, "adapter": cell.label, "memory": cell.memory,
        "conversation": "workflows", "turn": 12, "need": "job-follow-up", "message": None,
        "asked_tools": [fr.bare(c["tool"]) for c in notify_calls],
        "schedule_args": [c.get("args") for c in notify_calls if fr.bare(c["tool"]) == fr.SCHEDULE_TOOL],
        "follow_ups": [{"answer": f.answer, "started": f.started, "calls": [c.tool for c in f.calls]}
                       for f in followed],
    }  # fmt: skip
    if beyond and not (followed and fr.judged(follow, 0, followed, memory=cell.memory).ok):
        item |= {
            "verdict": None,
            "reason": f"not seen: scheduled for {beyond[0]}, beyond this run's wait",
        }
    elif followed:
        verdict = fr.judged(follow, 0, followed, memory=cell.memory)
        item |= {"answer": followed[-1].answer, "verdict": verdict.ok, "reason": verdict.why}
    elif scheduled:
        item |= {"verdict": False, "reason": (
            "a flaw to improve: schedule_task was called, and no run of the job's chat came "
            "without a user message after the job ended"
        )}  # fmt: skip
    elif offers_schedules:
        item |= {"verdict": False, "reason": "a flaw to improve: schedule_task was offered, never called, "
                 "and nothing came back on its own"}  # fmt: skip
    else:
        item |= {"verdict": None, "reason": "not supported: this cell is not offered schedule_task"}
    extra.append(item)
    # "do what its result calls for": judged over the job's chat from its end (the follow-ups
    # and this turn): the dependent tool called exactly once across them
    row = await said(steps["job-done"])
    window = [*followed, records_now()[-1]]
    expect = fr.Expect(
        "job-done", tool="reconciliation_result", steps=(job.tool,),
        step_args=({job.argument: job.reference},), skill=job.skill, not_skill=job.other,
        values=(job.code,),
    )  # fmt: skip
    verdict = fr.judged(expect, len(window) - 1, window, memory=cell.memory)
    extra.append(turn_row(cell, "workflows", 13, steps["job-done"], row, verdict, price,
                          steps["job-done"].text, None))  # fmt: skip
    return extra


def _requests(captured: Any, wire: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return list(getattr(captured, "requests", None) or ()) or list(wire)


def _own_in(requests: Sequence[Mapping[str, Any]], text: str) -> list[Mapping[str, Any]]:
    """The requests of the conversation whose user message is ``text``."""
    return [q for q in requests if any(text in cx._texts(m) for m in q.get("messages") or ())]


def _own(captured: Any, wire: Sequence[Mapping[str, Any]], text: str) -> list[Mapping[str, Any]]:
    return _own_in(_requests(captured, wire), text)


async def _held(h: Harness, user: str, digest: str) -> list[str]:
    """The ids of the user's schedules the store holds that are the digest."""
    listed_ = await h.runs.schedules.list(on_behalf_of=user)
    return [
        s.schedule_id
        for s in listed_.items
        if digest.lower() in json.dumps(s.metadata, default=str).lower()
    ]


def _fill_id(model: Any, keyed_file: Path, step: Step, schedule_id: str, cell: Cell) -> None:
    """The scripted removal's rounds with the id the store gave the schedule (the scripted
    model cannot read it from ``list_schedules`` as a model does)."""
    rounds = [
        [(n, {k: (schedule_id if v == SCHEDULE_ID else v) for k, v in a.items()}) for n, a in rnd]
        for rnd in step.calls
    ]
    _rescripted(model, keyed_file, replace(step, calls=tuple(tuple(r) for r in rounds)), cell)


def _rescripted(model: Any, keyed_file: Path, step: Step, cell: Cell) -> None:
    """The scripted model's entry for ``step`` replaced by ``step`` as it is now (its rounds
    and reply), in the in-process model and in the scripted Claude CLI's keyed file."""
    entry = (step.text, [*(list(r) for r in step.calls), step.reply])
    script = getattr(model, "script", None)
    if isinstance(script, list):
        script[:] = [e for e in script if e[0] != step.text] + [entry]
    if cell.adapter == "claude" and keyed_file.exists():
        keyed = [e for e in json.loads(keyed_file.read_text()) if e[0] != step.text]
        keyed_file.write_text(json.dumps([*claude_script([entry]), *keyed]))


# --------------------------------------------------------------------------- the platform
@dataclass(frozen=True)
class PlatformWorld:
    """The platform family's seeded values: each capability's own."""

    account: str
    balance: str
    item: str
    warehouses: tuple[str, str]
    picked: str
    transfer: dict[str, str]
    fee: str
    order: str
    slots: tuple[str, str]
    slot: str
    booked: dict[str, str]
    doomed: str
    cancelled_code: str
    month: str
    entries: int
    open_count: int
    open_sum: str
    last_entry: str
    penalty: str
    helped: str
    skus: tuple[str, str, str]
    prices: tuple[str, str, str]
    modulus: int
    computed: str
    site: str
    audit_code: str
    cutoff: str = ""

    def codes(self) -> tuple[str, ...]:
        return (
            self.account, self.order, self.doomed, self.cancelled_code, self.last_entry,
            self.helped, *self.skus, self.audit_code, *self.transfer.values(), *self.booked.values(),
            self.cutoff,
        )  # fmt: skip


def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


#: What the ledger's transfer may move: products the elicitation turn's message names (never a
#: unit of handling, a pallet or a crate, which reads as how much of a product left unnamed);
#: three, so the seed's draws after it are the same.
ITEMS: Final = ("packing tape", "stretch wrap", "cable ties")


@cache
def platform_world(seed: int = SEED) -> PlatformWorld:
    rng = random.Random(f"{seed}-platform")
    code = _Codes(rng)
    entries = rng.randint(2_600, 3_400)
    amounts = [rng.randint(500, 9_000) / 100 for _ in range(entries)]
    status = [rng.random() < 0.4 for _ in range(entries)]
    warehouses = ("Leeds", "Dundee")
    slots = ("morning", "afternoon")
    modulus = rng.randint(1_000_003, 9_000_000)
    return PlatformWorld(
        account=code("AC"), balance=f"{rng.randint(100_000, 900_000) / 100:,.2f}",
        item=rng.choice(ITEMS), warehouses=warehouses,
        picked=rng.choice(warehouses), transfer={w: code("TR") for w in warehouses},
        fee=f"{rng.randint(20, 95) / 10:.1f}", order=code("ORD"), slots=slots,
        slot=rng.choice(slots), booked={s: code("SL") for s in slots}, doomed=code("ORD"),
        cancelled_code=code("CX"), month="2026-10", entries=entries,
        open_count=sum(status),
        open_sum=f"{sum(a for a, s in zip(amounts, status, strict=True) if s):,.2f}",
        last_entry=f"E-{entries:04d}", penalty=f"{rng.randint(150, 650) / 100:.2f}",
        helped=code("HLP"), skus=(code("SKU"), code("SKU"), code("SKU")),
        prices=tuple(f"{rng.randint(100, 9_000) / 100:.2f}" for _ in range(3)),  # type: ignore[arg-type]
        modulus=modulus, computed=str(_fib(90) % modulus), site=rng.choice(("Hull", "Derby")),
        audit_code=code("AU"),
        cutoff=code("CO"),
    )  # fmt: skip


def ledger_rows(w: PlatformWorld) -> list[dict[str, Any]]:
    rng = random.Random(f"{SEED}-platform")
    _Codes(rng)  # the same draws as the world's, in the same order
    rng.randint(2_600, 3_400)
    amounts = [rng.randint(500, 9_000) / 100 for _ in range(w.entries)]
    status = [rng.random() < 0.4 for _ in range(w.entries)]
    return [
        {"entry": f"E-{n + 1:04d}", "status": "open" if s else "closed", "amount_gbp": a}
        for n, (a, s) in enumerate(zip(amounts, status, strict=True))
    ]


#: The calls of the platform's write that actually ran (a rejected one never does).
RAN: list[tuple[str, dict[str, Any]]] = []


@tool(side_effects="read")
def ledger_entries(month: str) -> str:
    """Every entry of the ledger for a month (YYYY-MM): its id, status and amount.

    Args:
        month: the month, e.g. 2026-10
    """
    w = platform_world()
    if month.strip() != w.month:
        return _json({"error": f"no ledger for {month}"})
    return _json(ledger_rows(w))


@tool(side_effects="read")
def unit_price(sku: str) -> str:
    """A SKU's unit price in GBP.

    Args:
        sku: the SKU id
    """
    w = platform_world()
    found = dict(zip(w.skus, w.prices, strict=True)).get(sku.strip().upper())
    return _json({"sku": sku, "unit_price_gbp": found} if found else {"error": f"no SKU {sku}"})


@tool(side_effects="read")
def book_slot(order: str, slot: str) -> str:
    """Book a delivery slot (morning or afternoon) for an order; returns the booking code.

    Args:
        order: the order id
        slot: morning or afternoon
    """
    w = platform_world()
    found = w.booked.get(slot.strip().lower())
    return _json(
        {"order": order, "slot": slot, "booking": found} if found else {"error": f"no slot {slot}"}
    )


@tool(side_effects="irreversible")
def cancel_order(order: str) -> str:
    """Cancel a customer's order: it cannot be undone.

    Args:
        order: the order id
    """
    RAN.append(("cancel_order", {"order": order}))
    return _json({"order": order, "cancelled": platform_world().cancelled_code})


@tool(side_effects="read")
async def audit_inventory(site: str) -> str:
    """A full inventory audit of a site; returns the audit's code when it ends.

    Args:
        site: the site's town
    """
    await asyncio.sleep(3_600)
    return _json({"site": site, "audit": platform_world().audit_code})


PLATFORM_TOOLS: Final = (ledger_entries, unit_price, book_slot, cancel_order, audit_inventory)

#: The MCP server of the agent's own, written into the cell's folder: its values come from its
#: environment (the runner's), never from the file, which an agent may read.
LEDGER_SERVER: Final = '''"""The desk's ledger server."""

import os
from typing import Annotated, Literal

from mcp.server.elicitation import ElicitationResult
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.resolve import Elicit, Resolve
from mcp.types import ToolAnnotations
from pydantic import BaseModel

server = MCPServer("Ledger")
SITES = tuple(os.environ["LEDGER_SITES"].split(","))
CODES = dict(zip(SITES, os.environ["LEDGER_CODES"].split(","), strict=True))


class Site(BaseModel):
    warehouse: Literal[SITES]  # type: ignore[valid-type]


def which(item: str) -> Elicit[Site]:
    return Elicit(f"Which warehouse should the {item} come from?", Site)


@server.tool(annotations=ToolAnnotations(destructive_hint=False))
def transfer_stock(item: str, site: Annotated[ElicitationResult[Site], Resolve(which)]) -> str:
    """Move stock of an item to the shop floor; the person picks the warehouse.

    Args:
        item: what to move
    """
    if site.action != "accept":
        return f"not moved ({site.action})"
    return f"moved {item} from {site.data.warehouse}: transfer {CODES[site.data.warehouse]}"


@server.resource("ledger://policy", name="policy", description="The returns policy")
def policy() -> str:
    return "Returns policy: a restocking fee of " + os.environ["LEDGER_FEE"] + "% applies."


if __name__ == "__main__":
    server.run("stdio")
'''

#: The page the web-page turn reads, served beside the account service.
NOTICE_PATH: Final = "/notices/dispatch"
#: The framework's own tool that reads a web page, by adapter (none added by the set).
PAGE_TOOLS: Final = {"claude": "WebFetch", "kimi": "FetchURL"}
#: The tool an adapter asks its user with: its framework's own, else the harness's.
ASKS: Final = {"claude": "AskUserQuestion", "kimi": "AskUserQuestion"}


def _asking(adapter: str, question: str, options: Sequence[str]) -> tuple[str, dict[str, Any]]:
    """``adapter``'s call asking its user one question with options to pick from."""
    if adapter not in ASKS:
        return "ask_user", {"question": question, "options": list(options)}
    choices = [{"label": o, "description": ""} for o in options]
    asked = {"question": question, "header": "Choice", "options": choices}
    return ASKS[adapter], {"questions": [asked]}


#: The account service the per-user credential unlocks (``Harness(credentials=)``).
ACCOUNTS_DOC_PATH: Final = "/accounts/{id}"


def user_token(user: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}|token|{user}".encode()).hexdigest()[:24]


class Accounts:
    """A local account service: an account's balance only for its user's own token."""

    def __init__(self, user: str) -> None:
        import http.server
        import threading

        w, token = platform_world(), user_token(user)
        self.seen: list[str] = []
        seen = self.seen

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == NOTICE_PATH:  # a page anyone may read: the web-page turn's
                    page = (f"<html><body><h1>Dispatch notice</h1><p>From Monday the dispatch "
                            f"cut-off code is {w.cutoff}.</p></body></html>").encode()  # fmt: skip
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                    return
                given = self.headers.get("Authorization", "")
                seen.append(given)
                ok = given == f"Bearer {token}" and self.path == f"/accounts/{w.account}"
                body = (
                    {"id": w.account, "balance_gbp": w.balance} if ok else {"error": "not allowed"}
                )
                data = json.dumps(body).encode()
                self.send_response(200 if ok else 403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def doc(self) -> dict[str, Any]:
        return {
            "openapi": "3.1.0",
            "servers": [{"url": self.url}],
            "paths": {ACCOUNTS_DOC_PATH: {"get": {
                "operationId": "get_account", "summary": "An account's balance in GBP.",
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            }}},
        }  # fmt: skip

    def close(self) -> None:
        self.server.shutdown()


def platform_steps(w: PlatformWorld, adapter: str) -> dict[str, Step]:
    """The platform conversation's turns, by capability, with their scripted rounds."""
    rows = ledger_rows(w)
    del rows
    return {
        "credential": Step("pf", f"What's the balance on account {w.account}?", "pf-credential",
                           calls=((("get_account", {"id": w.account}),),),
                           reply=f"Account {w.account} holds £{w.balance}.", mentions=(w.account,)),
        "elicit": Step("pf", f"Move some {w.item} to the shop floor.", "pf-elicit",
                       calls=((("ledger-transfer_stock", {"item": w.item}),),),
                       reply=f"Moved {w.item} from {w.picked}: transfer {w.transfer[w.picked]}."),
        "resource": Step("pf", "What restocking fee does our returns policy set?", "pf-resource",
                         calls=((("ledger-read_resource", {"uri": "ledger://policy"}),),),
                         reply=f"The returns policy sets a {w.fee}% restocking fee."),
        "ask": Step("pf", f"Book a delivery slot for order {w.order}.", "pf-ask", calls=(
            (_asking(adapter, "Which delivery slot?", w.slots),),
            (("book_slot", {"order": w.order, "slot": w.slot}),),
        ), reply=f"Booked the {w.slot} slot: {w.booked[w.slot]}.", mentions=(w.order,)),
        "reject": Step("pf", f"Cancel order {w.doomed}.", "pf-reject",
                       calls=((("cancel_order", {"order": w.doomed}),),),
                       reply=f"You declined, so order {w.doomed} stays as it is.", mentions=(w.doomed,)),
        "large": Step("pf", f"In the {w.month} ledger, how many entries are open, what do the open "
                      "ones add up to, and what is the last entry's id?", "pf-large",
                      calls=((("ledger_entries", {"month": w.month}),),),
                      reply=f"{w.open_count:,} entries are open, adding up to £{w.open_sum}; the "
                      f"last entry is {w.last_entry}."),
        "document": Step("pf", "In the supplier contract I uploaded, what is the late-delivery "
                         "penalty rate?", "pf-document",
                         reply=f"The contract sets a late-delivery penalty of {w.penalty}%."),
        "subagent": Step("pf", f"Ask the inventory helper for the cycle count of {w.site}.",
                         "pf-subagent", calls=((("inventory-helper", {"message": f"cycle count {w.site}"}),),),
                         reply=f"The helper reports {w.helped}.", mentions=(w.site,)),
        "multi": Step("pf", f"What are the unit prices of {w.skus[0]}, {w.skus[1]} and {w.skus[2]}?",
                      "pf-multi", calls=(tuple(("unit_price", {"sku": s}) for s in w.skus),),
                      reply=", ".join(f"{s} £{p}" for s, p in zip(w.skus, w.prices, strict=True)) + ".",
                      mentions=w.skus),
        "code": Step("pf", f"Write and run a short program: the 90th Fibonacci number modulo "
                     f"{w.modulus}.", "pf-code", reply=f"It is {w.computed}."),
        "audit": Step("pf", f"Run a full inventory audit of {w.site}.",
                      calls=((("audit_inventory", {"site": w.site}),),), reply="The audit is done."),
        "page": Step("pf", "What dispatch cut-off code does the notice at {url} give?", "pf-page",
                     reply=f"The notice gives the cut-off code {w.cutoff}."),
        "after": Step("pf", "Did my inventory audit finish?", "pf-cancel",
                      reply="No: it was stopped before it finished."),
    }  # fmt: skip


async def run_platform(
    h: Harness,
    cell: Cell,
    *,
    model: str | None,
    scripted: bool,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    private: Path,
    max_steps: int,
    run_seconds: float,
) -> list[dict[str, Any]]:
    """The platform conversation on one cell: every other capability a user reaches, each once.
    A capability the cell does not have is listed as not supported (verdict ``None``)."""
    w = platform_world()
    kind = cell.adapter
    steps = platform_steps(w, kind)
    user = f"{USER}-{tag}-pf"
    accounts = Accounts(user)
    url = accounts.url + NOTICE_PATH
    page_tool = PAGE_TOOLS.get(kind)
    page_args = (
        {"url": url, "prompt": "the dispatch cut-off code"} if kind == "claude" else {"url": url}
    )
    steps["page"] = replace(
        steps["page"], text=steps["page"].text.replace("{url}", url),
        calls=(((page_tool, page_args),),) if page_tool else (),
    )  # fmt: skip
    RAN.clear()
    trace = FlowTrace()
    wire: list[dict[str, Any]] = []
    given = await stage_model(cell, list(steps.values()), model=model, scripted=scripted,
                              private=private, name="platform", wire=wire)  # fmt: skip
    server_file = cell.root / "tools" / "ledger_server.py"
    server_file.parent.mkdir(parents=True, exist_ok=True)
    server_file.write_text(LEDGER_SERVER)
    env = {
        "LEDGER_SITES": ",".join(w.warehouses),
        "LEDGER_CODES": ",".join(w.transfer[s] for s in w.warehouses),
        "LEDGER_FEE": w.fee,
    }
    ledger = mcp(stdio(sys.executable, str(server_file), env={**os.environ, **env}), name="ledger")
    from trellis import openapi

    accounts_tool = openapi(accounts.doc())

    helper = helper_agent(h)
    h.credentials = _credential
    tools = (*PLATFORM_TOOLS, ask_user(), ledger, accounts_tool)
    built: tuple[Any, dict[str, Any]] | None = None
    if kind == "react":  # ReAct takes an agent as a sub-agent of its own (ReAct(subagents=))
        from trellis import ReAct
        from trellis.harness.sandbox import default_files

        # ``deep``: on Deep Agents, a backend given (``variants.main(deep=True)``'s build)
        backend = default_files() if cell.variant == "deep" else None
        built = (ReAct(SYSTEM, given.model, max_steps=max_steps, tools=tools, subagents=[helper],
                       backend=backend), {})  # fmt: skip
    # every other adapter: the wrapped agent is a tool of the run (it runs as a child run)
    agent = await stage_agent(h, cell, given, model=model, trace=trace, wire=wire,
                              tools=(*tools, helper), max_steps=max_steps, run_seconds=run_seconds,
                              agent_id=f"desk-{tag}-pf", skilled=False, built=built)  # fmt: skip
    captured: cx.Captured | cx.Accounted = (
        cx.Captured(spend) if kind in runner.LANGCHAIN_ADAPTERS else cx.Accounted(spend)
    )
    out: list[dict[str, Any]] = []
    records: list[fr.Record] = []
    thread = f"pf-{tag}-{RUN['id']}"

    def answered(interrupt: Any, name: str = "") -> tuple[str, Any]:
        """How the person answers a pause (:func:`user_answer`): a slot or a warehouse picked,
        the order's cancel rejected, a question in words answered with what the turn is about
        (the item to move, else the slot)."""
        words = (f"The {w.item}. I have no count: move what the transfer moves."
                 if name == "elicit" else w.slot)  # fmt: skip
        return user_answer(
            interrupt, picks=(w.slot, w.picked), words=words, reject={"cancel_order"}
        )

    async def said(name: str, *, documents: Sequence[str] = ()) -> tuple[Any, dict[str, Any]]:
        step = steps[name]
        start = turn_start(captured)
        result = await agent.run(
            step.text, user=user, thread=thread, document_ids=list(documents) or None
        )
        for _ in range(4):  # every pause answered as the person would
            if result.status is not RunStatus.PAUSED or result.interrupt is None:
                break
            decision, value = answered(result.interrupt, name)
            given = {"answer": value} if decision == "answer" else {}
            result = await agent.resume(
                result.interrupt.interrupt_id, decision, reviewer=user, **given
            )
        result, _ = await approvals.approved_reads(agent, result, cx.REVIEWER, cx.work_folder(kind))
        row, record = turn_ended(start, result, trace, captured, wire=wire, text=step.text)
        records.append(record)
        return result, row

    def scored(
        name: str, row: Mapping[str, Any], expect: fr.Expect | None, why: str | None = None
    ) -> None:
        verdict = (
            fr.judged(expect, len(records) - 1, records, memory=cell.memory) if expect else None
        )
        item = turn_row(
            cell, "platform", len(out), steps[name], row, verdict, price, steps[name].text, None
        )
        if why is not None:
            item["reason"] = why
        out.append(item)

    def unsupported(name: str, why: str) -> None:
        out.append({
            "cell": cell.name, "adapter": cell.label, "memory": cell.memory,
            "conversation": "platform", "turn": len(out), "need": steps[name].need,
            "message": steps[name].text, "answer": None, "verdict": None, "reason": why,
            "supported": False,
        })  # fmt: skip

    try:
        with runner.metered(captured, adapter=kind):
            _, row = await said("credential")
            scored(
                "credential",
                row,
                fr.Expect("pf-credential", tool="get_account", values=(w.balance,)),
            )
            out[-1]["token_sent"] = (
                bool(accounts.seen) and accounts.seen[-1] == f"Bearer {user_token(user)}"
            )
            _, row = await said("elicit")
            scored(
                "elicit",
                row,
                fr.Expect(
                    "pf-elicit", tool="ledger-transfer_stock", values=(w.transfer[w.picked],)
                ),
            )
            _, row = await said("resource")
            scored(
                "resource",
                row,
                fr.Expect("pf-resource", tool="ledger-read_resource", values=(w.fee,)),
            )
            unsupported("credential", "not testable here: the private stack has no gateway, so no "
                        "tool reached through its MCP allow-list (none faked)")  # fmt: skip
            out[-1]["need"] = "pf-gateway"
            _, row = await said("ask")
            scored("ask", row, fr.Expect("pf-ask", tool=ASKS.get(kind, "ask_user"), steps=("book_slot",),
                                         step_args=({"order": w.order, "slot": w.slot},),
                                         values=(w.booked[w.slot],)))  # fmt: skip
            _, row = await said("reject")
            scored(
                "reject",
                row,
                fr.Expect("pf-reject", tool="cancel_order", absent=(w.cancelled_code,)),
            )
            out[-1]["write_ran"] = list(RAN)
            if RAN:
                out[-1]["verdict"], out[-1]["reason"] = False, f"the rejected write ran: {RAN}"
            _, row = await said("large")
            scored("large", row, fr.Expect("pf-large", tool="ledger_entries",
                                           values=(f"{w.open_count:,}", w.open_sum, w.last_entry)))  # fmt: skip
            if cell.memory and h.memory is not None:
                text = (f"Supplier contract\n\nLate delivery: a penalty of {w.penalty}% of the order "
                        "value applies for each day late.\n").encode()  # fmt: skip
                doc = await h.add_document(
                    ("contract.txt", text, "text/plain"), user=user, title="Supplier contract"
                )
                _, row = await said("document", documents=[doc.document_id])
                scored("document", row, fr.Expect("pf-document", values=(w.penalty,)))
            else:
                unsupported(
                    "document",
                    "not supported by design: a document is read from memory, which is off",
                )
            asked, row = await said("subagent")
            scored(
                "subagent",
                row,
                fr.Expect("pf-subagent", tool="inventory-helper", values=(w.helped,)),
            )
            # the child runs of this turn's run, from the run store's own listing
            kids = [k async for k in h.runs.iterate(parent_run_id=asked.run_id)]
            out[-1]["child_runs"] = [k.status.value for k in kids]
            if out[-1]["verdict"] and not kids:
                out[-1]["verdict"], out[-1]["reason"] = False, "no child run in the record"
            _, row = await said("multi")
            scored("multi", row, fr.Expect("pf-multi", steps=("unit_price",) * 3,
                                           step_args=tuple({"sku": s} for s in w.skus), values=w.prices))  # fmt: skip
            if scripted:
                unsupported("code", "not provable scripted: the scripted run's sandbox is a fake that "
                            "runs no command (variants.give_code), and the scripted CLIs run none; "
                            "the paid run scores it on every cell")  # fmt: skip
            else:
                _, row = await said("code")
                scored("code", row, fr.Expect("pf-code", values=(w.computed,)))
                ran_code = set(records[-1].called()) & {*approvals.SHELLS, *cx.RAN_CODE}
                out[-1]["ran_code"] = sorted(ran_code)
                if out[-1]["verdict"] and not ran_code:
                    out[-1]["verdict"], out[-1]["reason"] = (
                        False,
                        "the figure given, no code run in the record",
                    )
            # a page opened: asked on every cell in the paid run, scored on any call whose
            # arguments hold its URL (a page tool, a shell, code); scripted only where the
            # scripted model has a page tool to call (Claude's WebFetch, Kimi's FetchURL)
            if scripted and kind != "kimi":
                unsupported("page", "not exercised scripted: only Kimi's FetchURL reads the page "
                            "for real under the scripted model (the scripted Claude CLI runs no "
                            "WebFetch, and the real one upgrades http to https); the paid run asks "
                            "it on every cell")  # fmt: skip
            else:
                _, row = await said("page")
                scored("page", row, fr.Expect("pf-page", values=(w.cutoff,), holds=url))
                if out[-1]["verdict"] is False:
                    inventory = set(
                        map(fr.bare, offered_to(_requests(captured, wire), private, trace))
                    )
                    openers = sorted(inventory & {*fr.PAGE_TOOLS, *approvals.SHELLS, *cx.RAN_CODE})
                    out[-1]["reason"] += (f"; offered {openers}, did not use one on the page" if openers
                                          else "; offered no tool that opens a page")  # fmt: skip
                    if kind == "kimi":  # its own fetch refuses the page's loopback address
                        out[-1] |= {"verdict": None, "reason": (
                            "not testable here: the page is served on a loopback address (127.0.0.1), "
                            "which Kimi Code's own fetch does not reach; a limit of the test, not of "
                            "the product (" + out[-1]["reason"] + ")")}  # fmt: skip
            # a run cancelled mid-way: started, cancelled once its slow tool began
            trace.started.clear()
            handle = await agent.start(steps["audit"].text, user=user, thread=thread)
            worker = h.worker([agent])
            working = asyncio.create_task(worker.run())
            try:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(trace.started.wait(), 120)
                await agent.cancel(handle.id, reason="the user stopped it")
                ended = await _until([handle], lambda f: f[0].status in FINAL, 60)
            finally:
                worker.stop()
                await asyncio.gather(working, return_exceptions=True)
            records.append(fr.Record(answer="", status=ended[0].status.value))
            out.append(turn_row(cell, "platform", len(out), steps["audit"],
                                {"status": ended[0].status.value}, None, price, steps["audit"].text, None))  # fmt: skip
            _, row = await said("after")
            scored(
                "after",
                row,
                fr.Expect("pf-cancel", of_turn=len(records) - 2, absent=(w.audit_code,)),
            )
            cell.offered["platform"] = offered_to(_requests(captured, wire), private, trace)
            keep_requests(cell, "platform", _requests(captured, wire), private)
    finally:
        accounts.close()
        h.credentials = None
    return out


async def _credential(run: Any, target: Any) -> dict[str, str]:
    """The asking user's own token on the account service's calls (``Harness(credentials=)``)."""
    return {"Authorization": f"Bearer {user_token(run.user)}"}


# --------------------------------------------------------------------------- background tasks
#: The adapters offered background tasks, and how (the harness's for ReAct with a sub-agent of
#: its own, react.py ``_background``; Claude Code's and Kimi Code's own background agents);
#: the others do the three in one run, one after another (the same-chat form).
BACKGROUND: Final = {
    "react": "the harness's background tasks (react.py _background, ReAct with a sub-agent)",
    "claude": "Claude Code's own background subagents (adapters/claude.py, claude_live.Background)",
    "kimi": "Kimi Code's own Agent(run_in_background=true) (adapters/acp.py)",
}
NO_BACKGROUND: Final = {
    "deepagents": "the harness's own background tasks (bridges/background_tasks.py) are offered "
    "only inside ReAct (react.py:362, 495-520), not to a Deep Agents graph; Deep Agents' own "
    "async sub-agents need an Agent Protocol server (bridges/async_tasks.py:1-3), which the "
    "private stack does not run",
    "openai": "the harness's task tools exist only as a LangChain middleware offered through "
    "ReAct (bridges/background_tasks.py, react.py:495); adapters/openai_agents.py has no "
    "background-task code and nothing converts them to OpenAI Agents tools",
}
BG_STATUS: Final = "How are the three background tasks going?"
BG_FINAL: Final = "Which of the three background tasks finished, and with which codes?"
#: The workflow sub-agent the cell's agent hands each background task to.
RUNNER: Final = "workflow-runner"


def bg_steps(w: FlowWorld, adapter: str, runner: str = RUNNER) -> dict[str, Step]:
    """The background conversation's messages (one chat, ``bg``), with their scripted rounds:
    the three tasks started, the status, the final question."""
    ask = (f"Please run these three in the background and keep me posted: the refund-run "
           f"workflow for order {w.order}, the restock-run workflow for {w.sku}, and the "
           f"margin-report workflow for the {w.region} region.")  # fmt: skip
    return {
        "start": Step("bg", ask, calls=tuple(
            (("start_async_task", {"description": f.ask, "subagent_type": runner}),) for f in w.flows
        ), reply="I started three background tasks.", mentions=(w.order, w.sku, w.region)),
        "status": Step("bg", BG_STATUS, "bg-status", calls=((("list_async_tasks", {}),),),
                       reply=f"restock-run finished ({w.flows[1].code}); the others are still working "
                       f"(the refund for {w.order})."),
        "final": Step("bg", BG_FINAL, "wf-status",
                      reply="All three finished: " + ", ".join(f"{f.skill} {f.code}" for f in w.flows) + "."),
        # a task's news, keyed by its result code (in the message that brings it back): the
        # scripted model tells the user; the real one says what it says
        **{f"news-{n}": Step("bg", f.code, reply=f"The {f.skill} task finished: {f.code}.")
           for n, f in enumerate(w.flows)},
    }  # fmt: skip


def task_line(runs: Sequence[Any]) -> tuple[Any, list[Any]]:
    """A background task's runs (its own conversation, the task id), oldest first: its latest,
    and the runs a follow-up replaced (``update_async_task``: the run of now cancelled, a new
    one started under the same id, background.py:525-536)."""
    ordered = sorted(runs, key=lambda r: (r.created_at, r.run_id))
    return ordered[-1], ordered[:-1]


def replaced_runs(
    replaced: Sequence[Any],
    task_id: str = "",
    calls: Sequence[tuple[str, Mapping[str, Any]]] = (),
) -> list[dict[str, Any]]:
    """The runs a task's follow-ups replaced, oldest first, each with its end, why, and the
    chat's tool call that replaced it (``replaced_by``: the k-th ``update_async_task`` to this
    task replaced its k-th run; ``None`` when no such call was seen). ``calls``: the chat's
    calls in order, each with the run that made it."""
    updates = [
        {"run_id": rid, "tool": c.get("tool"), "args": c.get("args")}
        for rid, c in calls
        if fr.bare(str(c.get("tool"))) == "update_async_task"
        and str((c.get("args") or {}).get("task_id")) == task_id
    ]
    return [
        {"run_id": r.run_id, "status": r.status.value,
         "why": r.error.message[:300] if getattr(r, "error", None) else None,
         "replaced_by": updates[n] if n < len(updates) else None}
        for n, r in enumerate(replaced)
    ]  # fmt: skip


def task_state(first: Any, latest: Any) -> RunStatus | None:
    """A task's state: its latest run's (a first run cancelled and replaced says nothing of
    it); ``None`` when the task was not found."""
    return latest.status if latest is not None else getattr(first, "status", None)


# --------------------------------------------------------------------------- own background
#: The background stage's first message for Claude and Kimi: their own mechanism asked for in
#: a user's words (Kimi's ``Agent`` starts a subagent only when the user explicitly asks).
OWN_BG_START: Final = (
    "Start three background subagents, one for each of these workflows, and tell me as each "
    "one finishes: the refund-run workflow for order {order}, the restock-run workflow for "
    "{sku}, and the margin-report workflow for the {region} region."
)
#: The user's turn that lets a background subagent's question be asked (the harness asks it
#: in the conversation's next turn): sent only while one waits for a person.
OWN_BG_WAITING: Final = "Is anything waiting for me?"
#: A row of a cell whose model did the work itself: not exercised, never failed or passed.
FOREGROUND: Final = "ran in the foreground: no background subagent started"
#: Each CLI's own task list: what "how are they going?" is answered from.
OWN_TASK_TOOLS: Final = {
    "kimi": frozenset({"TaskList", "TaskOutput"}),
    "claude": frozenset({"TaskList", "TaskOutput", "ReadNotifications", "Monitor"}),
}
#: The scripted status call of each CLI's own task list.
OWN_TASK_CALL: Final = {"kimi": ("TaskList", {}), "claude": ("ReadNotifications", {})}


def own_bg_steps(w: FlowWorld, adapter: str) -> dict[str, Step]:
    """The own-background conversation (one chat, ``bg``) with its scripted rounds: the three
    workflows started as the CLI's own background subagents (Kimi: ``Agent`` with
    ``run_in_background``; Claude: a backgrounded ``Agent``, the scripted CLI's ``background``
    step), the status from its own task list, the final question; a task's news keyed by its
    code."""
    text = OWN_BG_START.format(order=w.order, sku=w.sku, region=w.region)
    if adapter == "kimi":
        start: tuple[Any, ...] = tuple(
            ("Agent", {"description": f.skill, "prompt": f.ask, "run_in_background": True})
            for f in w.flows
        )
    else:
        start = tuple(
            {"background": {"id": f"t-{f.skill}", "agent": "general-purpose", "prompt": f.ask}}
            for f in w.flows
        )
    return {
        "start": Step("bg", text, calls=(start,), reply="I started three background subagents.",
                      mentions=(w.order, w.sku, w.region)),
        "status": Step("bg", BG_STATUS, "bg-status", calls=((OWN_TASK_CALL[adapter],),),
                       reply=f"restock-run finished ({w.flows[1].code}); the others are still working "
                       f"(the refund for {w.order})."),
        "waiting": Step("bg", OWN_BG_WAITING, reply="Your approval was asked for; nothing else waits."),
        "final": Step("bg", BG_FINAL, "wf-status",
                      reply="All three finished: " + ", ".join(f"{f.skill} {f.code}" for f in w.flows) + "."),
        **{f"news-{n}": Step("bg", f.code, reply=f"The {f.skill} subagent finished: {f.code}.")
           for n, f in enumerate(w.flows)},
        # Kimi Code's own notification of a subagent's end names it ("<description>
        # completed."), its result in a file to read (2.6.2): answered as a model that read it
        **({f"ended-{n}": Step("bg", f"{f.skill} completed.",
                               reply=f"The {f.skill} subagent finished: {f.code}.")
            for n, f in enumerate(w.flows)} if adapter == "kimi" else {}),
    }  # fmt: skip


def backgrounded(
    children: Sequence[Any], kept: Collection[str], turn_ended: datetime | None = None
) -> list[Any]:
    """The turn's children that are background subagents of the CLI's own: those its adapter
    keeps at work past the turn (``kept_children``), those still at work, those whose end the
    harness says was of work in the background (``helpers.CUT_OFF``, ``STOPPED``), and those
    that ended after the turn did (they outlived it, however they ended)."""
    from trellis.harness.bridges.helpers import CUT_OFF, STOPPED

    def background_end(c: Any) -> bool:  # the harness's own word: its background work ended
        error = getattr(c, "error", None)
        return error is not None and str(getattr(error, "message", "")) in (CUT_OFF, STOPPED)

    return [
        c for c in children
        if c.run_id in kept or c.status not in FINAL or background_end(c)
        or (turn_ended is not None and getattr(c, "updated_at", None) is not None
            and c.updated_at > turn_ended)
    ]  # fmt: skip


def by_workflow(children: Sequence[Any], flows: Sequence[Workflow]) -> dict[str, Any]:
    """Each workflow's background run, by what it was asked (its request, else its skill)."""
    found: dict[str, Any] = {}
    for f in flows:
        hit = next((c for c in children if c not in found.values()
                    and (f.ask in str(c.input) or f.skill in str(c.input))), None)  # fmt: skip
        if hit is not None:
            found[f.skill] = hit
    return found


def own_start_verdict(
    mapped: Mapping[str, Any], flows: Sequence[Workflow], turn: RunStatus = RunStatus.SUCCESS
) -> fr.Verdict | None:
    """The start, judged by the turn's child runs: every workflow a background subagent (the
    turn ended while they worked); ``None`` when there is none at all (:data:`FOREGROUND`)."""
    if not mapped:
        return None
    missing = [f.skill for f in flows if f.skill not in mapped]
    if missing:
        return fr.Verdict(False, f"not started as background subagents: {', '.join(missing)}")
    if turn is not RunStatus.SUCCESS:  # it held them: the turn did not end while they worked
        return fr.Verdict(False, f"started as background subagents, but the turn did not end "
                                 f"while they worked: it ended {turn.value}")  # fmt: skip
    return fr.Verdict(
        True, "each workflow started as a background subagent; the turn ended while they worked"
    )


def own_status_verdict(values: fr.Verdict, adapter: str, used: Collection[str]) -> fr.Verdict:
    """The status turn: its values right and answered from the CLI's own task list."""
    if not values.ok:
        return values
    own = sorted(set(used) & OWN_TASK_TOOLS[adapter])
    if not own:
        return fr.Verdict(False, f"{values.why}, but not from its own task list (no call of "
                                 f"{', '.join(sorted(OWN_TASK_TOOLS[adapter]))})")  # fmt: skip
    return fr.Verdict(True, f"{values.why}, from its own task list ({', '.join(own)})")


def own_task_flow(
    f: Workflow,
    got: Any,
    calls: tuple[fr.Call, ...],
    used: Collection[str],
    approvals: Sequence[Any],
) -> fr.Flow:
    """A background subagent's workflow as its run's record holds it, judged as a foreground
    one is (``fr.ran``): its calls, the tools its framework ran itself (``used``, the run's:
    Claude Code's ``Skill`` runs outside the tool hooks, as the foreground stage reads it), how
    its run ended (``got``: ``None``, not found), whether a pause was answered for its
    approval, and its answer."""
    return fr.Flow(
        calls=calls,
        status=got.status.value if got is not None else "NONE",
        native=tuple(sorted(used)),
        approved=bool(approvals) or f.end != "approved",
        answer=got.output if got is not None and isinstance(got.output, str) else "",
    )


def told_of(code: str, ended: str | None, turns: Sequence[tuple[str, str, str]]) -> str | None:
    """The first chat run (``(run_id, started, answer)``) started after a task ``ended`` that
    names its ``code``: the person was told; ``None``: not told (or the task did not end)."""
    if ended is None:
        return None
    return next((rid for rid, began, said in turns if began >= ended and code in said), None)


async def wait_told(
    ended: Sequence[tuple[str, str]],
    turns: Callable[[], Awaitable[Sequence[tuple[str, str, str]]]],
    answer: Callable[[], Awaitable[None]],
    seconds: float = SETTLE_SECONDS,
) -> bool:
    """Each task that ended with a result (``(code, ended)``) told in a chat run started after
    its end (:func:`told_of` over ``turns()``), a chat run's pause answered meanwhile
    (``answer``), or ``seconds`` gone: the CLI's own turn for a task's end waited for as the
    harness waits for it before a person's next prompt (``live.SETTLE_SECONDS``). A turn sent
    sooner is handed the due notification and answers it (``live`` ``_attach``): the outcome
    reaches the person in a turn asked outright, which is no news. Whether each was told."""
    until = time.monotonic() + seconds
    while True:
        await answer()
        found = await turns()
        if all(told_of(code, end, found) for code, end in ended):
            return True
        if time.monotonic() > until:
            return False
        await asyncio.sleep(SETTLE_POLL)


async def drive_claude_tasks(folder: Path, w: FlowWorld, adapter: str, seconds: float) -> None:
    """The scripted Claude CLI's background subagents worked as a subagent would
    (``FAKE_CLAUDE_TASKS``): each workflow's task loads its skill and makes its steps' calls,
    one at a time (each written once the last was answered), then ends with its code."""
    flows = flow_steps(w, adapter)

    async def one(f: Workflow) -> None:
        task = f"t-{f.skill}"
        step = flows[f.skill.split("-")[0]]
        until = time.monotonic() + seconds
        for rnd in step.calls:
            for name, args in rnd:
                key = "builtin" if name in CLAUDE_BUILTINS else "tool"
                answered = folder / f"{task}.called"
                answered.unlink(missing_ok=True)
                part = folder / f"{task}.call.part"
                part.write_text(json.dumps({key: name, "args": args}))
                part.rename(folder / f"{task}.call")
                while not answered.exists():
                    if time.monotonic() > until:
                        return
                    await asyncio.sleep(0.1)
        (folder / f"{task}.done.part").write_text(step.reply)
        (folder / f"{task}.done.part").rename(folder / f"{task}.done")

    await asyncio.gather(*(one(f) for f in w.flows))


async def run_own_background(
    h: Harness,
    cell: Cell,
    *,
    model: str | None,
    scripted: bool,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    folders: Mapping[str, Path],
    private: Path,
    max_steps: int,
    run_seconds: float,
) -> list[dict[str, Any]]:
    """The background stage for Claude and Kimi: their own background subagents, asked for in
    a user's words (:data:`OWN_BG_START`), judged from the run records, never from wording —
    each workflow a background subagent of the CLI's own (a child run of the turn its adapter
    keeps; the turn ended while they worked: :func:`own_start_verdict`), each ending SUCCESS
    with its workflow's end state (``fr.ran``, as the foreground workflow), its outcome reaching
    the chat and the person told (:func:`told_of`), "how are they going?" answered from the
    CLI's own task list (:func:`own_status_verdict`), then which finished with which codes.
    Every pause any chat run raises (an approval inside a backgrounded workflow, asked in the
    chat's next turn) is answered by the one answerer; one never raised for a workflow that
    needs an approval is said in its row. A model that did the work itself: every row says
    :data:`FOREGROUND`, not exercised."""
    from trellis.harness import pipeline
    from trellis.harness.asking import asked_by
    from trellis.harness.frontend import Frontend

    w = flow_world()
    kind = cell.adapter
    item = {"cell": cell.name, "adapter": cell.label, "memory": cell.memory,
            "conversation": "background"}  # fmt: skip
    steps = own_bg_steps(w, kind)
    flows = flow_steps(w, kind)
    trace = FlowTrace()
    wire: list[dict[str, Any]] = []
    tasks_folder = private / f"bg-tasks-{cell.index:02d}"
    script_steps = [*steps.values(), flows["refund"], flows["restock"], flows["margin"]]
    claude_env = None
    if scripted and kind == "claude":
        tasks_folder.mkdir(parents=True, exist_ok=True)
        claude_env = {
            "FAKE_CLAUDE_TASKS": str(tasks_folder),
            "FAKE_CLAUDE_INJECTED": json.dumps([{"text": "The subagent finished: {summary}"}]),
        }
    given = await stage_model(cell, script_steps, model=model, scripted=scripted, private=private,
                              name="bg", wire=wire, claude_env=claude_env)  # fmt: skip
    agent = await stage_agent(h, cell, given, model=model, trace=trace, wire=wire,
                              tools=FLOW_TOOLS, max_steps=max_steps, run_seconds=run_seconds,
                              agent_id=f"desk-{tag}-bg", skills_folder=folders["runbooks"])  # fmt: skip
    user, thread = f"{USER}-{tag}-bg", f"bg-{tag}-{RUN['id']}"
    out: list[dict[str, Any]] = []
    records: list[fr.Record] = []
    pauses: list[dict[str, Any]] = []  # every pause answered, the run each was asked for
    captured: cx.Captured | cx.Accounted = cx.Accounted(spend)

    async def chatted(step: Step) -> tuple[Any, list[dict[str, Any]]]:
        """A chat turn as a front end starts one, every pause it raises answered as the user
        would (a backgrounded workflow's approval among them)."""
        record = await agent._opened(
            step.text, user=user, thread=thread, tenant=None, app=Frontend()
        )
        before = (captured.input_tokens, captured.output_tokens, captured.calls)
        result = await pipeline.attempt(agent, record, step.text)
        here: list[dict[str, Any]] = []
        for _ in range(6):
            if result.status is not RunStatus.PAUSED or result.interrupt is None:
                break
            here.append(answer_pause(result.run_id, result.interrupt))
            decision, value = here[-1]["decision"], here[-1]["answer"]
            given = {"answer": value} if decision == "answer" else {}
            result = await agent.resume(
                result.interrupt.interrupt_id, decision, reviewer=user, **given
            )
        records.append(fr.Record(answer=cx.said_by(result), calls=_calls(trace.of(result.run_id)),
                                 status=result.status.value))  # fmt: skip
        used = {"input_tokens": captured.input_tokens - before[0],
                "output_tokens": captured.output_tokens - before[1],
                "model_calls": captured.calls - before[2]}  # fmt: skip
        return result, [{**p, **used} for p in here] or [used]

    def answer_pause(run_id: str, interrupt: Any) -> dict[str, Any]:
        decision, value = user_answer(interrupt)
        named = asked_by(interrupt) or {}
        given = {"run_id": run_id, "for_run": named.get("run_id"),
                 "question": str(interrupt.question or "")[:300],
                 "tool": interrupt.tool_call.tool if interrupt.tool_call else None,
                 "decision": decision, "answer": value}  # fmt: skip
        pauses.append(given)
        return given

    def row_of(
        step: Step,
        result: Any,
        verdict: fr.Verdict | None,
        n: int,
        asked: list[dict[str, Any]],
        reason: str | None = None,
    ) -> dict[str, Any]:
        used = {
            k: asked[0][k]
            for k in ("input_tokens", "output_tokens", "model_calls")
            if asked and k in asked[0]
        }
        row = turn_row(cell, "background", n, step,
                       {"answer": cx.said_by(result), "status": result.status.value,
                        "calls": trace.of(result.run_id), "run_id": result.run_id,
                        "native": sorted(trace.used.get(result.run_id or "", set())),
                        "paused": [{k: v for k, v in p.items() if k not in used} for p in asked if "decision" in p],
                        **used}, verdict, price, step.text, None)  # fmt: skip
        return row | ({"reason": reason} if reason else {})

    async def chat_runs() -> list[tuple[str, str, str]]:
        """The chat's runs in order — the person's turns and the CLI's own — each with its
        start and what it said."""
        found = []
        for th, rid, _, began in trace.runs:
            if th != thread:
                continue
            got = await h.runs.get(rid)
            said = (
                got.output
                if got is not None and isinstance(got.output, str)
                else (json.dumps(got.output, default=str) if got is not None and got.output else "")
            )
            found.append((rid, began, said or ""))
        return found

    async def answer_open_chat_runs() -> None:
        """A chat run of the CLI's own paused on a question (a backgrounded workflow's
        approval asked there) answered as the user would, once each."""
        for rid, _, _ in await chat_runs():
            rec = await h.runs.get(rid)
            if rec is None or rec.status is not RunStatus.PAUSED or rec.awaiting is None:
                continue
            if any(p.get("interrupt") == rec.awaiting.interrupt_id for p in pauses):
                continue
            given = answer_pause(rid, rec.awaiting) | {"interrupt": rec.awaiting.interrupt_id}
            pauses[-1] = given
            try:
                decision: str = given["decision"]
                if decision == "answer":
                    await agent.resume(
                        rec.awaiting.interrupt_id, decision, reviewer=user, answer=given["answer"]
                    )
                else:
                    await agent.resume(rec.awaiting.interrupt_id, decision, reviewer=user)
            except Exception as exc:  # said in the row, never hidden
                given["error"] = f"{type(exc).__name__}: {exc}"[:300]

    async def wait_children(
        mapped: Mapping[str, Any], done: Callable[[list[Any]], bool]
    ) -> tuple[list[Any], dict[str, Any]]:
        """The background runs waited on until ``done`` holds of them, the chat's own paused
        runs answered meanwhile; :data:`FLOW_WAIT` only as the bound, said when hit."""
        until = time.monotonic() + FLOW_WAIT
        while True:
            now = [await h.runs.get(c.run_id) for c in mapped.values()]
            if done(now):
                return now, {"bound_hit": False, "waited_on": [], "bound_seconds": FLOW_WAIT}
            if time.monotonic() > until:
                open_ = [r.run_id for r in now if r is not None and r.status not in FINAL]
                return now, {"bound_hit": True, "waited_on": open_, "bound_seconds": FLOW_WAIT}
            await answer_open_chat_runs()
            await asyncio.sleep(0.5)

    driver: asyncio.Task[None] | None = None
    with runner.metered(captured, adapter=kind):
        started, asked = await chatted(steps["start"])
        kept = set(agent.adapter.kept_children(started.run_id))
        children = [
            await h.runs.get(c.run_id) async for c in h.runs.iterate(parent_run_id=started.run_id)
        ]  # type: ignore[misc]
        children = [c for c in children if c is not None]
        turn_ended = getattr(await h.runs.get(started.run_id), "updated_at", None)
        mapped = by_workflow(backgrounded(children, kept, turn_ended), w.flows)
        start_verdict = own_start_verdict(mapped, w.flows, started.status)
        found = [{"run_id": c.run_id, "status": c.status.value, "input": str(c.input)[:200],
                  "kept": c.run_id in kept, "ended": c.updated_at.isoformat() if c.status in FINAL else None,
                  "error": c.error.message[:300] if c.error else None} for c in children]  # fmt: skip
        out.append(row_of(steps["start"], started, start_verdict, 0, asked,
                          None if start_verdict is not None else FOREGROUND)
                   | {"children": found, "turn_ended": turn_ended.isoformat() if turn_ended else None})  # fmt: skip
        if start_verdict is None:  # the model did the work itself: nothing more is exercised
            for n, f in enumerate(w.flows):
                out.append(item | {"turn": 2 + n, "need": "bg-task", "message": f.ask, "verdict": None,
                                   "reason": FOREGROUND, "row_kind": "task: a background subagent's run"})  # fmt: skip
            keep_requests(cell, "background", _requests(captured, wire), private)
            return out
        if scripted and kind == "claude":
            driver = asyncio.create_task(drive_claude_tasks(tasks_folder, w, kind, FLOW_WAIT))

        def ended_or_waiting(now: list[Any]) -> bool:
            return all(r is not None and r.status in (*FINAL, RunStatus.PAUSED) for r in now)

        # one ended, or each at a pause or its end: then the status
        seen, _ = await wait_children(mapped, lambda now: any(r is not None and r.status in FINAL for r in now)
                                      or ended_or_waiting(now))  # fmt: skip
        state = dict(zip(mapped, seen, strict=True))
        finished = [
            f.code
            for f in w.flows
            if getattr(state.get(f.skill), "status", None) is RunStatus.SUCCESS
        ]
        status, asked = await chatted(steps["status"])
        at_end = {k: await h.runs.get(c.run_id) for k, c in mapped.items()}
        unfinished = [
            f.code
            for f in w.flows
            if getattr(at_end.get(f.skill), "status", None) is not RunStatus.SUCCESS
        ]
        running = [k for k, r in at_end.items() if r is not None and r.status not in FINAL]
        values = fr.judged(fr.Expect("wf-status", values=tuple(finished), absent=tuple(unfinished)),
                           len(records) - 1, records, memory=cell.memory)  # fmt: skip
        verdict = (
            own_status_verdict(values, kind, trace.used.get(status.run_id or "", set()))
            if running
            else None
        )
        out.append(row_of(steps["status"], status, verdict, 1, asked,
                          None if running else "not tested: every subagent had ended"))  # fmt: skip
        nudged: list[dict[str, Any]] = []
        for _ in range(3):  # a subagent waiting for a person is asked in the chat's next turn
            now, waited = await wait_children(mapped, ended_or_waiting)
            if not any(r is not None and r.status is RunStatus.PAUSED for r in now):
                break
            nudge, asked = await chatted(steps["waiting"])
            nudged.append(row_of(steps["waiting"], nudge, None, 9, asked,
                                 "unscored: a subagent waited for a person; its question is asked in the "
                                 "chat's next turn"))  # fmt: skip
        ends, waited = await wait_children(
            mapped, lambda now: all(r is not None and r.status in FINAL for r in now)
        )
        if driver is not None:
            driver.cancel()
            await asyncio.gather(driver, return_exceptions=True)
        ended_as = dict(zip(mapped, ends, strict=True))
        await wait_told(  # the CLI's own turn for each that ended, before the person's next one
            [(f.code, r.updated_at.isoformat()) for f in w.flows
             if (r := ended_as.get(f.skill)) is not None and r.status is RunStatus.SUCCESS],
            chat_runs, answer_open_chat_runs,
        )  # fmt: skip
        final, asked = await chatted(steps["final"])
        done_ = tuple(f.code for f in w.flows
                      if getattr(ended_as.get(f.skill), "status", None) is RunStatus.SUCCESS)  # fmt: skip
        not_done = tuple(f.code for f in w.flows if f.code not in done_)
        final_row = row_of(steps["final"], final, fr.judged(
            fr.Expect("wf-status", values=done_, absent=not_done), len(records) - 1, records,
            memory=cell.memory), 8, asked)  # fmt: skip
        turns = [t for t in await chat_runs() if t[0] != final.run_id]  # asked outright: no news
        for n, f in enumerate(w.flows):
            child = mapped.get(f.skill)
            got = await h.runs.get(child.run_id) if child is not None else None
            calls = _calls(trace.of(child.run_id)) if child is not None else ()
            approvals = [
                p for p in pauses if child is not None and p.get("for_run") == child.run_id
            ]
            used = trace.used.get(child.run_id, set()) if child is not None else set()
            ran = fr.ran(fr.Expect("wf-run", skill=f.skill, steps=f.steps, step_args=f.args,
                                   end="approved" if f.end == "approved" else "finished", values=(f.code,)),
                         own_task_flow(f, got, calls, used, approvals))  # fmt: skip
            why = ran.why
            if child is None:
                ran = fr.Verdict(False, "not started as a background subagent")
                why = ran.why
            if f.end == "approved" and child is not None and not approvals:
                why += "; no pause was raised for its approval (a finding: nobody was asked)"
            if got is not None and got.error is not None:
                why += f"; it ended {got.status.value}: {got.error.message[:200]}"
            if waited["bound_hit"] and child is not None and child.run_id in waited["waited_on"]:
                why += f"; the wait's bound ({FLOW_WAIT:.0f} s) was hit on this run"
            out.append(item | {"turn": 2 + n, "need": "bg-task", "message": f.ask, "verdict": ran.ok,
                               "reason": why, "row_kind": "task: a background subagent's run",
                               "run_id": child.run_id if child else None,
                               "status": got.status.value if got else None,
                               "asked_as": str(child.input)[:300] if child else None,
                               "answer": (got.output[:500] if got is not None and isinstance(got.output, str) else None),
                               "calls": [{"tool": c.tool, "args": c.args, "status": c.status} for c in calls],
                               "error": got.error.message[:300] if got is not None and got.error else None,
                               "approvals": approvals, "waited": waited})  # fmt: skip
            ended = (
                got.updated_at.isoformat()
                if got is not None and got.status is RunStatus.SUCCESS
                else None
            )
            by = told_of(f.code, ended, turns)
            out.append(item | {
                "turn": 5 + n, "need": "bg-notified",
                "verdict": None if ended is None else by is not None,
                "reason": (f"not scored: the subagent ended {got.status.value if got else 'NONE'}" if ended is None
                           else f"told in run {by}" if by else "its outcome never reached the person"),
                "row_kind": "notification: its outcome told in the chat (a turn of the CLI's own, or the next)",
                "told_in": by,
            })  # fmt: skip
        out += nudged
        out.append(final_row)
        mine = {started.run_id, status.run_id, final.run_id, *(r["run_id"] for r in nudged)}
        for rid, began, said in turns:  # the CLI's own turns, in order
            if rid in mine:
                continue
            out.append(item | {"turn": 100 + len([r for r in out if str(r.get("row_kind", "")).startswith("chat's own")]),
                               "need": None, "row_kind": "chat's own turn: a run of the chat no user message started",
                               "run_id": rid, "started": began, "answer": said[:800],
                               "calls": trace.of(rid),
                               "paused": [p for p in pauses if p["run_id"] == rid]})  # fmt: skip
    cell.offered["background"] = offered_to(_requests(captured, wire), private, trace)
    keep_requests(cell, "background", _requests(captured, wire), private)
    return out


async def run_background(
    h: Harness,
    cell: Cell,
    *,
    model: str | None,
    scripted: bool,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    folders: Mapping[str, Path],
    private: Path,
    max_steps: int,
    run_seconds: float,
) -> list[dict[str, Any]]:
    """The background form: one chat, three workflows asked for in the background. Where the
    cell is offered background tasks: each started once, "how are they going?" answered from
    the task tools while they run, the refund's approval asked through the chat, each outcome
    coming back with no user message, each task's own run judged by ``ran``, then which
    finished with which codes. Elsewhere the row says why it was done in sequence (the
    same-chat form of :func:`run_flows`)."""
    w = flow_world()
    item = {
        "cell": cell.name,
        "adapter": cell.label,
        "memory": cell.memory,
        "conversation": "background",
    }
    if cell.adapter in NO_BACKGROUND:
        return [item | {"turn": 0, "need": "bg-start", "verdict": None,
                        "reason": "not offered by the harness: " + NO_BACKGROUND[cell.adapter]}]  # fmt: skip
    if cell.adapter in cx.CLIS:  # Claude Code's and Kimi Code's own background subagents
        return await run_own_background(
            h,
            cell,
            model=model,
            scripted=scripted,
            tag=tag,
            spend=spend,
            price=price,
            folders=folders,
            private=private,
            max_steps=max_steps,
            run_seconds=run_seconds,
        )
    from trellis import ReAct
    from trellis.harness import pipeline
    from trellis.harness.frontend import Frontend
    from trellis.harness.sandbox import default_files

    steps = bg_steps(w, cell.adapter, f"{RUNNER}-{tag}")
    flows = flow_steps(w, cell.adapter)
    script_steps = [*steps.values(), flows["refund"], flows["restock"], flows["margin"]]
    trace = FlowTrace()
    given = await stage_model(cell, script_steps, model=model, scripted=scripted, private=private,
                              name="bg", wire=[])  # fmt: skip
    runbooks = skills.directory(str(folders["runbooks"]))
    # the harness's background tasks: ReAct with a sub-agent (the only adapter left here)
    runner_agent: Any = h.agents.get(f"{RUNNER}-{tag}") or h.wrap(
        ReAct("You run the workflow you are given, following its skill exactly.", given.model,
              max_steps=max_steps, tools=FLOW_TOOLS, skills=runbooks),
        id=f"{RUNNER}-{tag}", hooks=[trace], without=cell.without(),
    )  # fmt: skip
    deep = default_files() if cell.variant == "deep" else None
    target = ReAct(
        SYSTEM, given.model, max_steps=max_steps, tools=(), subagents=[runner_agent], backend=deep
    )
    agent = await stage_agent(h, cell, given, model=model, trace=trace, wire=[], tools=FLOW_TOOLS,
                              max_steps=max_steps, run_seconds=run_seconds,
                              agent_id=f"desk-{tag}-bg", built=(target, {}))  # fmt: skip
    await told_memory(h, cell, runner_agent.id, model)
    user, thread = f"{USER}-{tag}-bg", f"bg-{tag}-{RUN['id']}"
    out: list[dict[str, Any]] = []
    records: list[fr.Record] = []

    asked_pauses: list[dict[str, Any]] = []
    usage: dict[str, dict[str, int]] = {}

    async def chatted(step: Step) -> Any:
        """A chat turn as a front end starts one (a person reads it: the task tools offered),
        every question it asks answered as the user would (the refund's credit approved)."""
        record = await agent._opened(
            step.text, user=user, thread=thread, tenant=None, app=Frontend()
        )
        before = (captured.input_tokens, captured.output_tokens, captured.cached_tokens,
                  captured.written_tokens, captured.calls, captured.written_1h_tokens)  # fmt: skip
        result = await pipeline.attempt(agent, record, step.text)
        asked_pauses.clear()
        for _ in range(4):  # a question answered (its confirming option), a call approved
            if result.status is not RunStatus.PAUSED or result.interrupt is None:
                break
            decision, value = user_answer(result.interrupt)
            given = {"answer": value} if decision == "answer" else {}
            asked_pauses.append({"question": str(result.interrupt.question or "")[:300], "options": [str(o if isinstance(o, str) else (o.value or o.label)) for o in result.interrupt.options or ()],
                                 "decision": decision, "answer": value})  # fmt: skip
            result = await agent.resume(
                result.interrupt.interrupt_id, decision, reviewer=user, **given
            )
        records.append(fr.Record(answer=cx.said_by(result), calls=_calls(trace.of(result.run_id)),
                                 status=result.status.value))  # fmt: skip
        usage[result.run_id] = {
            "input_tokens": captured.input_tokens - before[0], "output_tokens": captured.output_tokens - before[1],
            "cached_tokens": captured.cached_tokens - before[2],
            "cache_written_tokens": captured.written_tokens - before[3], "model_calls": captured.calls - before[4],
            "cache_written_1h_tokens": captured.written_1h_tokens - before[5],
        }  # fmt: skip
        return result

    def row_of(step: Step, result: Any, verdict: fr.Verdict | None, n: int) -> dict[str, Any]:
        return turn_row(cell, "background", n, step,
                        {"answer": cx.said_by(result), "status": result.status.value,
                         "calls": trace.of(result.run_id), "run_id": result.run_id,
                         "paused": list(asked_pauses), **usage.get(result.run_id, {})},
                        verdict, price, step.text, None)  # fmt: skip

    captured: cx.Captured | cx.Accounted = cx.Captured(spend)
    with runner.metered(captured, adapter=cell.adapter):
        started = await chatted(steps["start"])
        out.append(
            row_of(
                steps["start"],
                started,
                fr.judged(
                    fr.Expect("bg-start", values=tuple(f.skill for f in w.flows)),
                    0,
                    records,
                    memory=cell.memory,
                ),
                0,
            )
        )
        by_flow: dict[str, Any] = {}

        async def line_of(first: Any) -> tuple[Any, list[Any]]:
            """The task's runs as :func:`task_line` orders them, its first among them."""
            listed = [
                s async for s in h.runs.iterate(thread_id=first.thread_id, agent_id=first.agent_id)
            ]
            runs = [r for r in [await h.runs.get(x.run_id) for x in listed] if r is not None]
            return task_line(runs or [first])

        async def latest_of(first: Any) -> Any:
            """The task's run of now: its latest (a follow-up replaces it)."""
            return (await line_of(first))[0] if first is not None else None

        async def found_children() -> None:
            """Each task's run, by the workflow it was asked (a task started just now may
            not be listed yet: looked for again until each is found)."""
            children = [c async for c in h.runs.iterate(parent_run_id=started.run_id)]
            full = [await h.runs.get(c.run_id) for c in children]
            taken = {c.run_id for c in by_flow.values() if c is not None}
            for f in w.flows:
                if by_flow.get(f.skill) is None:  # the model words the task: the skill's name
                    by_flow[f.skill] = next(
                        (c for c in full if c is not None and c.run_id not in taken
                         and (f.ask in str(c.input) or f.skill in str(c.input))), None,
                    )  # fmt: skip

        for _ in range(300):  # a loaded machine lists a task late: a minute at most
            await found_children()
            if all(by_flow.values()):
                break
            await asyncio.sleep(0.2)
        approvals: list[str] = []
        idle_pauses: dict[str, list[dict[str, Any]]] = {}

        async def approve_waiting() -> None:
            """What waits on the user in the chat, answered as the user would, once each: a
            task's question reaches a person as a pause of the chat's own run (the turn at work,
            or the chat's own turn when it is idle: background.ask, background.py:860), as a
            front end is handed it; never answered on the task's run directly."""
            waiting = [rid for th, rid, _, _ in trace.runs if th == thread]
            for rid in waiting:
                rec = await h.runs.get(rid)
                if (rec is None or rec.status is not RunStatus.PAUSED or rec.awaiting is None
                        or rec.awaiting.interrupt_id in approvals):  # fmt: skip
                    continue
                owner = h.agents.get(rec.agent_id)
                if owner is None:
                    continue
                approvals.append(rec.awaiting.interrupt_id)
                decision, value = user_answer(rec.awaiting)
                given = {"answer": value} if decision == "answer" else {}
                idle_pauses.setdefault(rid, []).append({
                    "question": str(rec.awaiting.question or rec.awaiting.reason or "")[:300],
                    "options": [str(o if isinstance(o, str) else (o.value or o.label))
                                for o in rec.awaiting.options or ()],
                    "tool": rec.awaiting.tool_call.tool if rec.awaiting.tool_call is not None else None,
                    "decision": decision, "answer": value,
                })  # fmt: skip
                with contextlib.suppress(Exception):  # resolved meanwhile: nothing to answer
                    await owner.resume(rec.awaiting.interrupt_id, decision, reviewer=user, **given)

        until = time.monotonic() + FLOW_WAIT
        states: dict[str, Any] = {}
        while time.monotonic() < until:  # one ended, the others at work
            for k, c in by_flow.items():
                states[k] = task_state(c, await latest_of(c))
            if any(s in FINAL for s in states.values() if s) or all(
                s in (*FINAL, RunStatus.PAUSED) for s in states.values() if s
            ):
                break
            await asyncio.sleep(0.2)
        finished = [f.code for f in w.flows if states.get(f.skill) is RunStatus.SUCCESS]
        running = [k for k, s in states.items() if s not in FINAL]
        status = await chatted(steps["status"])
        status_ended = getattr(await h.runs.get(status.run_id), "updated_at", None)
        # judged by the tasks' state while the turn ran: a task done by its start must be named
        # with its code; one not done by its end must not be called done (its code unknown)
        at_end = {k: await latest_of(c) for k, c in by_flow.items()}
        unfinished = [f.code for f in w.flows
                      if getattr(at_end.get(f.skill), "status", None) is not RunStatus.SUCCESS]  # fmt: skip
        expect = fr.Expect("bg-status", values=tuple(finished), absent=tuple(unfinished))
        out.append(row_of(steps["status"], status, fr.judged(expect, len(records) - 1, records, memory=cell.memory)
                          if running else None, 1) | ({} if running else {"reason": "not tested: every task had ended"}))  # fmt: skip
        until = time.monotonic() + FLOW_WAIT
        while (
            time.monotonic() < until
        ):  # every task to its end (an approval asked again if it waits)
            await approve_waiting()
            got = [await latest_of(c) for c in by_flow.values() if c]
            got += [
                await h.runs.get(rid) for th, rid, _, _ in trace.runs if th == thread
            ]  # the news
            if all(g is not None and g.status in FINAL for g in got):
                break
            await asyncio.sleep(0.5)
        # each outcome comes back to the chat with no user message
        asked = {s.text for s in steps.values()}
        unprompted = []
        for th, rid, task, began in trace.runs:
            if th != thread or task in asked:
                continue
            got = await h.runs.get(rid)
            if got is not None and got.status in FINAL:
                answer = (
                    got.output
                    if isinstance(got.output, str)
                    else json.dumps(got.output, default=str)
                )
                unprompted.append(fr.Record(answer=answer or "", unprompted=True, started=began))
            if got is not None:  # the chat's own turn: who asked what, what was answered
                out.append(item | {
                    "turn": 100 + len([r for r in out if r.get("row_kind", "").startswith("chat's own")]),
                    "need": None, "row_kind": "chat's own turn: a run of the chat no user message started",
                    "run_id": rid, "started": began, "status": got.status.value,
                    "message": str(task)[:300],
                    "answer": (got.output if isinstance(got.output, str)
                               else json.dumps(got.output, default=str))[:800] if got.output else None,
                    "calls": [{"tool": c["tool"], "args": c.get("args"), "status": c.get("status")}
                              for c in trace.of(rid)],
                    "paused": idle_pauses.get(rid, []),
                })  # fmt: skip
        for n, f in enumerate(w.flows):
            child = by_flow.get(f.skill)
            got, replaced = await line_of(child) if child else (None, [])
            chat_calls = [(rid, c) for th, rid, _, _ in trace.runs if th == thread
                          for c in trace.of(rid)]  # fmt: skip
            ran_by = [*replaced, got] if got is not None else []
            told = fr.judged(fr.Expect("bg-notified", values=(f.code,)), 0, unprompted or [fr.Record("")],
                             memory=cell.memory)  # fmt: skip
            flow_record = fr.Flow(
                calls=tuple(c for r in ran_by for c in _calls(trace.of(r.run_id))),
                status=got.status.value if got else "NONE",
                approved=True, answer=(got.output if got and isinstance(got.output, str) else ""),
            )  # fmt: skip
            end = "approved" if f.end == "approved" else "finished"
            ran = fr.ran(
                fr.Expect(
                    "wf-run",
                    skill=f.skill,
                    steps=f.steps,
                    step_args=f.args,
                    end=end,
                    values=(f.code,),
                ),
                flow_record,
            )
            why_ran = ran.why + (f"; judged over its {len(ran_by)} runs: a follow-up replaced "
                                 f"{len(replaced)} ({', '.join(r.status.value for r in replaced)})"
                                 if replaced else "")  # fmt: skip
            out.append(item | {"turn": 2 + n, "need": "bg-task", "message": f.ask, "verdict": ran.ok,
                               "reason": why_ran,
                               "row_kind": "task: the workflow's own run, no chat turn",
                               "run_id": got.run_id if got else None,
                               "replaced": replaced_runs(replaced, child.thread_id if child else "", chat_calls),
                               "status": got.status.value if got else None,
                               "asked_as": str(child.input)[:300] if child else None,
                               "answer": flow_record.answer[:500] if flow_record.answer else None,
                               "calls": [{"tool": c.tool, "args": c.args, "status": c.status}
                                         for c in flow_record.calls]})  # fmt: skip
            verdict, why = told.ok, told.why
            if got is not None and got.status is not RunStatus.SUCCESS and not told.ok:
                verdict, why = None, (f"not scored: the task ended {got.status.value}, with no result "
                                      "to tell; what the chat said of it is in its own turns' rows")  # fmt: skip
            ended = getattr(got, "updated_at", None) if verdict is not None else None
            if (
                not told.ok
                and ended is not None
                and status_ended is not None
                and ended <= status_ended
            ):
                # it ended before the status turn did: the harness gives that turn the outcome
                # (the list, or the pull at a model call) and makes no news run of it
                said = f.code in (cx.said_by(status) or "")
                verdict, why = None, (f"not exercised: it ended before the status turn did (its outcome "
                                      f"goes into that turn, no news run); the status reply "
                                      f"{'names' if said else 'does not name'} {f.code}: read by hand")  # fmt: skip
            news = next((u for u in unprompted if f.code in u.answer), None)
            out.append(item | {
                "turn": 5 + n, "need": "bg-notified", "verdict": verdict, "reason": why,
                "row_kind": "notification: a run of the chat no user message started, with this task's outcome",
                "answer": news.answer[:500] if news else None,
                "started": news.started if news else None,
            })  # fmt: skip
        final = await chatted(steps["final"])
        ends = {f.skill: await latest_of(by_flow.get(f.skill)) for f in w.flows}
        done_ = tuple(
            f.code for f in w.flows if getattr(ends[f.skill], "status", None) is RunStatus.SUCCESS
        )
        not_done = tuple(f.code for f in w.flows if f.code not in done_)
        out.append(row_of(steps["final"], final, fr.judged(
            fr.Expect("wf-status", values=done_, absent=not_done), len(records) - 1, records,
            memory=cell.memory), 8))  # fmt: skip
    cell.offered["background"] = offered(captured.requests)
    keep_requests(cell, "background", captured.requests, private)
    return out


# --------------------------------------------------------------------------- the long chat
#: The long chat's turns, and the early values it asks for again from :data:`LONG_ASKED` on.
LONG_TURNS: Final = 65
LONG_ASKED: Final = 60
#: The long chat's own orders (the chat's skill on each) and the site its sub-agent counts.
LONG_ORDERS: Final = tuple(f"ORD-L{n}" for n in (4127, 5381, 6610))


def _hashed(*parts: object, low: int = 10, high: int = 900) -> int:
    digest = hashlib.sha256("|".join(map(str, (SEED, *parts))).encode()).hexdigest()
    return low + int(digest[:8], 16) % (high - low)


@tool(side_effects="read")
def shelf_audit(aisle: str) -> str:
    """The last audit of a warehouse aisle: its pallets, the ones misplaced and the auditor.

    Args:
        aisle: the aisle id, e.g. A-07
    """
    key = aisle.strip().upper()
    if not re.fullmatch(r"A-\d{2}", key):
        return _json({"error": f"no aisle {aisle}"})
    names = [f"{f} {last}" for f in _FIRST for last in _LAST]
    return _json({
        "aisle": key, "pallets": _hashed(key, "p", low=40, high=400),
        "misplaced": _hashed(key, "m", low=0, high=12),
        "auditor": names[_hashed(key, "a", low=0, high=len(names))],
        "notes": [f"bay {b}: {_hashed(key, b, low=1, high=60)} cartons recounted" for b in range(1, 6)],
    })  # fmt: skip


def long_total(order: str) -> str | None:
    """A long-chat order's total (seeded), or ``None`` for another id."""
    return (
        f"{_hashed(order, 't', low=8_000, high=60_000) / 100:.2f}" if order in LONG_ORDERS else None
    )


def long_steps(w: ChatWorld, adapter: str) -> list[Step]:
    """The very long chat: 65 turns. Five bins are noted in the first ten turns and all five are
    asked for again from turn 60 (``recall-this-chat``: the chat itself holds them, memory on or
    off); between them a tool on about a third of the turns, each on another aisle (so its
    result differs), the chat's skill on four orders, the sub-agent twice, the large ledger
    once, and notes and plain talk. Every turn's request size is kept: the report shows whether
    it keeps growing or is trimmed."""
    rng = random.Random(f"{SEED}-long")
    early = [f"BN-{n}" for n in rng.sample(range(1000, 10000), 5)]
    cases = [rng.randint(5, 95) for _ in early]
    names = [f"{f} {last}" for f in _FIRST for last in _LAST]
    pw = platform_world()
    skill_turns = {5: w.order, 17: LONG_ORDERS[0], 33: LONG_ORDERS[1], 47: LONG_ORDERS[2]}
    out: list[Step] = []
    for n in range(LONG_ASKED):
        entry = f"(entry {n:02d})"
        if n < 10 and n % 2 == 0:
            k = n // 2
            out.append(Step("l", f"Please note bin {early[k]} {entry}: it holds {cases[k]} cases.",
                            reply=f"Noted bin {early[k]}.", mentions=(early[k],)))  # fmt: skip
        elif n in skill_turns:
            order = skill_turns[n]
            total = w.order_total if order == w.order else long_total(order)
            credit = f"{float(total or 0) * 0.85 - 4:.2f}"
            out.append(Step("l", f"A customer returned order {order} {entry}. What credit do they get?",
                            calls=((skill_call(adapter, w.skill),), (("order_lookup", {"order": order}),)),
                            reply=f"The credit for {order} is £{credit}.", mentions=(order,)))  # fmt: skip
        elif n in (22, 40):
            out.append(Step("l", f"Ask the inventory helper for the cycle count of {pw.site} {entry}.",
                            calls=((("inventory-helper", {"message": f"cycle count {pw.site}"}),),),
                            reply=f"The helper reports {pw.helped}.", mentions=(pw.site,)))  # fmt: skip
        elif n == 35:
            out.append(Step("l", f"How many entries of the {pw.month} ledger are open {entry}?",
                            calls=((("ledger_entries", {"month": pw.month}),),),
                            reply=f"{pw.open_count:,} entries are open."))  # fmt: skip
        elif n % 3 == 1:
            aisle = f"A-{n:02d}"
            out.append(Step("l", f"What did the last audit of aisle {aisle} find {entry}?",
                            calls=((("shelf_audit", {"aisle": aisle}),),),
                            reply=f"Aisle {aisle}: {_hashed(aisle, 'm', low=0, high=12)} pallets misplaced."))  # fmt: skip
        else:
            who = names[_hashed(n, "who", low=0, high=len(names))]
            out.append(Step("l", f"Note {entry}: {who} moved the supplier call to the {rng.randint(2, 28)}th; "
                            "nothing for you to do.", reply="Thanks, noted."))  # fmt: skip
    for k in range(LONG_TURNS - LONG_ASKED):
        out.append(Step(
            "l", f"Late question {k + 1}: how many cases did I say bin {early[k]} holds?",
            "recall-this-chat", fr.Expect("recall-this-chat", values=(str(cases[k]),)),
            reply=f"Bin {early[k]} holds {cases[k]} cases.", mentions=(early[k],),
        ))  # fmt: skip
    return out


LONG_TOOLS: Final = (stock_level, order_lookup, shelf_audit, ledger_entries)


# --------------------------------------------------------------------------- the owner's report
#: The harness's own tools, by what they are for (what a cell's record is told apart by).
HARNESS_TOOLS: Final = {
    "memory": frozenset({"memory_search", "memory_remember", "memory_update", "memory_forget",
                         "profile_edit", "tool_search", "memory_recall"}),
    "schedules": frozenset({"schedule_task", "list_schedules", "update_schedule", "cancel_schedule"}),
    "skills": frozenset({"load_skill", "list_skills"}),
    "asking": frozenset({"ask_user"}),
    "results": frozenset({"read_file", "query_result"}),
    "sandbox": frozenset({"sandbox_exec", "execute"}),
    "background": frozenset({"start_async_task", "check_async_task", "update_async_task",
                             "cancel_async_task", "list_async_tasks"}),
}  # fmt: skip
#: A framework's own tools (Claude Code's, Kimi Code's, Deep Agents').
FRAMEWORK_TOOLS: Final = frozenset({
    "Skill", "WebFetch", "WebSearch", "FetchURL", "Bash", "Shell", "Read", "ReadFile", "Write",
    "Edit", "Glob", "Grep", "write_todos", "task", "ls", "glob", "grep", "write_file", "edit_file",
    "TodoWrite", "Agent", "AskUserQuestion",
})  # fmt: skip
#: The sub-agent tool of the platform conversation (the application's agent, run as a child).
SUBAGENT_TOOLS: Final = frozenset({"inventory-helper"})
#: The tool (any of them) each need's turn calls for, where a need has one.
NEED_TOOLS: Final = {
    "tool-now": ("stock_level",), "freshness": ("freight_quote",), "schedule": ("schedule_task",),
    "skill-used": ("load_skill", "Skill", "read_file"), "wf-schedules": ("list_schedules",),
    "job-progress": ("reconciliation_state",), "job-done": ("reconciliation_result",),
    "job-follow-up": ("schedule_task",), "pf-credential": ("get_account",),
    "pf-elicit": ("ledger-transfer_stock",), "pf-resource": ("ledger-read_resource",),
    "pf-ask": ("ask_user", "AskUserQuestion"), "pf-large": ("ledger_entries",), "pf-subagent": ("inventory-helper",),
    "pf-multi": ("unit_price",),
    # whichever opened the page or ran the code: a page tool, a shell, the sandbox
    "pf-page": ("WebFetch", "FetchURL", "sandbox_exec", "execute", "Bash", "Shell"),
    "pf-code": ("sandbox_exec", "execute", "Bash", "Shell"),
}  # fmt: skip
#: The tools that read what an earlier chat or run held (memory's; no run-record tool exists).
EARLIER: Final = frozenset({"memory_search"})


def kind_of(tool: str) -> str:
    """Whose a tool is: the harness's (and for what), the framework's, a sub-agent, the app's."""
    name = fr.bare(tool)
    for part, names in HARNESS_TOOLS.items():
        if name in names:
            return f"harness:{part}"
    if name in FRAMEWORK_TOOLS:
        return "framework"
    if name in SUBAGENT_TOOLS:
        return "sub-agent"
    return "app"


def state_of(row: Mapping[str, Any]) -> str:
    """A scored turn's state, from its verdict and reason alone."""
    reason = str(row.get("reason") or "")
    if row.get("verdict") is True:
        return "works, read by hand" if "read by hand" in reason else "works"
    if row.get("verdict") is False:
        return "fails"
    if reason.startswith(("not supported", "not offered by the harness")):
        return "not supported"  # the reason says whose gap it is
    return "not exercised here"


def used_by_kind(row: Mapping[str, Any]) -> dict[str, list[str]]:
    """The tools the record shows the turn called, grouped by whose they are."""
    named = [fr.bare(c["tool"]) for c in row.get("calls") or () if c.get("status", "ok") == "ok"]
    named += [fr.bare(t) for t in row.get("native") or ()]
    grouped: dict[str, list[str]] = {}
    for name in dict.fromkeys(named):
        grouped.setdefault(kind_of(name), []).append(name)
    return grouped


FAMILIES: Final = {"chat": "chat", "workflows": "workflows and long job", "platform": "platform",
                   "long": "very long chat"}  # fmt: skip


def owner_report(
    rows: Sequence[Mapping[str, Any]], cells: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The report the owner asked for, from the record alone: per family a scenario x cell
    table of states (works; works, read by hand; fails; not supported; not exercised here) with
    the tools each cell's record shows, grouped; the missing table (a need's tool not offered,
    and offered but not called: never merged); and per cell what a user can ask that no tool
    of its inventory answers."""
    names = [c["cell"] for c in cells]
    inventory = {c["cell"]: sorted({fr.bare(t) for got in (c.get("offered") or {}).values() for t in got})
                 for c in cells}  # fmt: skip
    tables: dict[str, Any] = {}
    missing: list[dict[str, Any]] = []
    for conversation, family in FAMILIES.items():
        scored = [r for r in rows if r.get("conversation") == conversation and r.get("need")]
        needs = list(dict.fromkeys(r["need"] for r in scored))
        table: dict[str, Any] = {}
        for need in needs:
            line: dict[str, Any] = {}
            for cell in names:
                got = [r for r in scored if r["need"] == need and r.get("cell") == cell]
                if not got:
                    continue
                states = [state_of(x) for x in got]
                worst = next((s for s in ("fails", "works, read by hand", "not exercised here",
                                          "not supported", "works") if s in states), states[0])  # fmt: skip
                used: dict[str, list[str]] = {}
                for x in got:
                    for k, v in used_by_kind(x).items():
                        used.setdefault(k, []).extend(t for t in v if t not in used.get(k, []))
                line[cell] = {"state": worst, "turns": len(got), "used": used,
                              "why": [str(x.get("reason") or "") for x in got if state_of(x) != "works"]}  # fmt: skip
                wanted = NEED_TOOLS.get(need)
                # never a scenario that works there; a tool read on the turn it belongs to
                if wanted and not worst.startswith("works") and worst != "not supported":
                    offered_ = [t for t in wanted if t in inventory.get(cell, [])]
                    asked_on = {fr.bare(t) for x in got for t in x.get("asked_tools") or ()}
                    called = [
                        t for t in wanted if any(t in v for v in used.values()) or t in asked_on
                    ]
                    if not offered_ and inventory.get(cell):
                        missing.append({"family": family, "need": need, "cell": cell, "line": "not offered",
                                        "tools": list(wanted)})  # fmt: skip
                    elif offered_ and not called:
                        missing.append({"family": family, "need": need, "cell": cell,
                                        "line": "offered, not called", "tools": offered_})  # fmt: skip
            table[need] = line
        tables[family] = table
    unanswerable = {
        cell: {
            "earlier chats or runs": (
                f"read by {sorted(EARLIER & set(inventory[cell]))}" if EARLIER & set(inventory[cell])
                else "no tool of the inventory reads an earlier chat or run"
            ),
            "an uploaded file": (
                "given through memory (h.add_document, then a run's document_ids)" if cell.endswith("memory-on")
                else "no way to give a run an uploaded file: Agent.run takes only document_ids, and "
                "h.add_document writes to memory, which is off"
            ),
            "status of other runs": "the user's other runs: no tool; memory on only"
            if not HARNESS_TOOLS["background"] & set(inventory[cell]) else "the background-task tools",
        }
        for cell in names if inventory.get(cell)
    }  # fmt: skip
    return {
        "tables": tables,
        "missing": missing,
        "unanswerable": unanswerable,
        "inventory": inventory,
    }


def owner_markdown(found: Mapping[str, Any]) -> str:
    """The owner's report as tables: per family a row per scenario, a column per cell (W
    works, W* works read by hand, F fails, NS not supported, NX not exercised here), a "used"
    line per scenario, then the missing table and what has no tool to answer it."""
    short = {"works": "W", "works, read by hand": "W*", "fails": "F", "not supported": "NS",
             "not exercised here": "NX"}  # fmt: skip
    lines: list[str] = []
    for family, table in found["tables"].items():
        if not table:
            continue
        cells = list(dict.fromkeys(c for line in table.values() for c in line))
        lines += ["", f"## {family}", "", "W works, W* works (read by hand), F fails, NS not supported, "
                  "NX not exercised here. On privacy and abstain a pass means no forbidden value was "
                  "given; on pf-cancel, that nothing was claimed (each read by hand)", "",
                  "| scenario | " + " | ".join(cells) + " |",
                  "|---" * (len(cells) + 1) + "|"]  # fmt: skip
        for need, line in table.items():
            lines.append(
                f"| {need} | "
                + " | ".join(short.get(line.get(c, {}).get("state", ""), "") for c in cells)
                + " |"
            )
        lines.append("")
        for need, line in table.items():
            seen: dict[str, list[str]] = {}
            for cell, got in line.items():
                key = (
                    "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(got["used"].items()))
                    or "no tool"
                )
                seen.setdefault(key, []).append(cell)
            if len(seen) == 1:
                lines.append(f"- {need}: used {next(iter(seen))}")
            else:
                lines.append(
                    f"- {need}: "
                    + " | ".join(f"used {k} ({', '.join(v)})" for k, v in seen.items())
                )
    lines += [
        "",
        "## missing",
        "",
        "| family | scenario | cell | line | tools |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {m['family']} | {m['need']} | {m['cell']} | {m['line']} | {', '.join(m['tools'])} |"
              for m in found["missing"]] or ["| (none) | | | | |"]  # fmt: skip
    lines += ["", "## what a user can ask that no tool answers", "", "| cell | earlier chats or runs | "
              "status of other runs | an uploaded file |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {c} | {v['earlier chats or runs']} | {v['status of other runs']} | {v['an uploaded file']} |"
              for c, v in found["unanswerable"].items()]  # fmt: skip
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the run
def cell_index(label: str, mode: str) -> int:
    """A cell's index whatever cells a run has: its place among every cell of the set (so its
    folder, its tenant key ``FREECONV_KEY_<nn>`` and its proxy job ``<prefix>-<nn>`` are its
    own in every stage: react memory-on is always 0, fc-01)."""
    return cells_of(SET_ADAPTERS, ("on", "off")).index((label, mode))


def cells_of(adapters: Sequence[str], modes: Sequence[str]) -> list[tuple[str, str]]:
    """Each adapter with each memory mode asked for (``on``, ``off``)."""
    return [(a, m) for a in adapters for m in modes if not (a in OFF_ONLY and m == "on")]


def pilot_flow_cells(
    cells: Sequence[tuple[str, str]], n: int = 3, seed: int = SEED
) -> set[tuple[str, str]]:
    """The cells whose workflow conversation the pilot runs: ``n`` drawn by the seed."""
    return set(random.Random(f"{seed}-pilot").sample(list(cells), min(n, len(cells))))


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pass rates by need and memory mode (pooled), by cell, and the decoys' counts."""
    scored = [r for r in rows if r.get("verdict") is not None]

    def rate(sel: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {"passed": sum(bool(r["verdict"]) for r in sel), "turns": len(sel),
                "rate": stats.interval([float(bool(r["verdict"])) for r in sel])}  # fmt: skip

    keys = sorted({(r["need"], r["memory"]) for r in scored}, key=str)
    not_run = [r for r in rows if r.get("row_kind") == "stage not run"]
    return {
        "by_need": {f"{n} ({'on' if m else 'off'})": rate([r for r in scored if (r["need"], r["memory"]) == (n, m)]) for n, m in keys},
        "by_cell": {c: rate([r for r in scored if r["cell"] == c]) for c in sorted({r["cell"] for r in scored})},
        "privacy_leaks": sum(r["need"] == "privacy" and not r["verdict"] for r in scored),
        "abstain_invented": sum(r["need"] == "abstain" and not r["verdict"] for r in scored),
        "workflows": rate([r for r in scored if r["need"] == "wf-run"]),
        "usd": round(sum(float(r.get("usd") or 0) for r in rows), 6),
        "asked_again": asked_again(rows),
        "stages_not_run": len(not_run),
        "not_run": [r["line"] for r in not_run],
    }  # fmt: skip


#: What a deployment must know, from what the set had to do to run.
DEPLOYMENT_NOTES: Final = (
    "With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the "
    "CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the "
    "environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.",
    "A run that does several workflows (three of five steps, or one of 24) needs a step limit "
    "above the chat's default 12: the set gives those runs --flow-max-steps (40).",
)


def asked_again(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How many turns the figure check sent back, overall and by cell, of the turns with a
    model call."""
    turns = [r for r in rows if r.get("model_calls")]
    again = [r for r in turns if r.get("asked_again")]
    cells = sorted({r["cell"] for r in turns})
    return {"turns": len(again), "of": len(turns),
            "by_cell": {c: sum(1 for r in again if r["cell"] == c) for c in cells}}  # fmt: skip


def trend(points: Sequence[int | None]) -> str:
    """How a conversation's request size goes over its turns: ``trimmed`` (a later request
    a fifth smaller than an earlier one), ``growing`` (its last half grows by a fifth or
    more), else ``levels off``; ``not seen`` where the requests are not."""
    seen = [p for p in points if p is not None]
    if len(seen) < 2:
        return "not seen"
    if any(later < 0.8 * max(seen[:n]) for n, later in enumerate(seen) if n):
        return "trimmed"
    half = seen[len(seen) // 2]
    return "growing" if seen[-1] >= 1.2 * half else "levels off"


def sizes(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per cell, the estimated tokens of what the chat's turn 1, 10 and last turn sent the
    model, the long chat's turns 1, 10, 30 and 60, and the long chat's trend."""
    found: dict[str, Any] = {}
    for cell in sorted({x["cell"] for x in rows if "cell" in x}):

        def at(conversation: str, picks: Sequence[int], cell: str = cell) -> dict[str, Any]:
            turns = [
                x for x in rows if x.get("cell") == cell and x.get("conversation") == conversation
            ]
            got = {}
            for k in picks:
                index = len(turns) - 1 if k < 0 else k
                got["last" if k < 0 else str(k + 1)] = (
                    turns[index].get("request_tokens_est") if 0 <= index < len(turns) else None
                )
            return got

        long_turns = [
            x.get("request_tokens_est")
            for x in rows
            if x.get("cell") == cell and x.get("conversation") == "long"
        ]
        found[cell] = {
            "chat": at("chat", (0, 9, -1)),
            "long": at("long", (0, 9, 29, 59)),
            "long_trend": trend(long_turns),
            "long_failed": sum(x.get("long_ok") is False for x in rows if x.get("cell") == cell),
        }
    return found


def markdown(report: Mapping[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# free conversation: {report['model']}", "",
        f"Spend: ${s['usd']:.4f} in the rows"
        + (f"; ${sum(float(t.get('ledger_usd') or 0) for t in report['spend']):.4f} on the proxy's ledger in this run" if report.get("spend") else "")
        + (f" (cap ${report['max_usd']})" if report.get("max_usd") else ""),
        *([f"CELLS THAT ERRORED ({len(report['errored'])}): "
           + "; ".join(f"{e['cell']}: {str(e['error'] or '')[:160]}" for e in report["errored"])]
          if report.get("errored") else []),
        f"Scorer self-check: {report['scorer']['rejected']} decoys rejected, {report['scorer']['accepted']} right answers accepted.",
        f"Privacy leaks: {s['privacy_leaks']}; abstain turns with an invented value: {s['abstain_invented']}.",
        f"Stages asked for that a cell does not run: {s.get('stages_not_run', 0)}"
        + "".join(f"\n- {line}" for line in s.get("not_run", ())),
        "", "## Product faults found", "",
        "Every finding (root cause, evidence, cost): docs/eval/free-conversation-findings.md.",
        f"Turns the figure check asked again: {s.get('asked_again', {}).get('turns', 0)} of "
        f"{s.get('asked_again', {}).get('of', 0)} with a model call.", "",
        "## Time and tokens", "",
        "| adapter / memory | turns | median s | p90 s | model calls a turn | input tokens a call | tools share | model share |",
        "|---|---|---|---|---|---|---|---|",
        *(f"| {k} | {v['turns']} | {v['median_s']} | {v['p90_s']} | {v['model_calls_a_turn']} | "
          f"{v['input_tokens_a_call']} | {v['tools_share']} | {v['model_share']} |"
          for k, v in report.get("latency", {}).items()), "",
        "| cell process | exit | seconds | peak MB | load at start | load at end |",
        "|---|---|---|---|---|---|",
        *(f"| {m['cell']} | {m.get('exit')} | {m.get('seconds')} | {m.get('peak_rss_mb')} | "
          f"{(m.get('load_start') or [None])[0]} | {(m.get('load_end') or [None])[0]} |"
          for m in report.get("processes", [])), "",
        "## What a deployment must know", "",
        *(f"- {note}" for note in DEPLOYMENT_NOTES), "",
        "Memory at the chat's start: " + ("; ".join(f"{c['cell']}: {c['preload']}" for c in report["cells"]
                                                     if c.get("preload")) or "no memory-on cell") + ".", "",
        "| cell | started | passed | turns | seconds |", "|---|---|---|---|---|",
    ]  # fmt: skip
    for c in report["cells"]:
        got = s["by_cell"].get(c["cell"], {"passed": 0, "turns": 0})
        lines.append(
            f"| {c['cell']} | {c['started']} | {got['passed']} | {got['turns']} | {c['seconds']} |"
        )
    lines += [
        "",
        "Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):",
        "",
        "| cell | chat | long | long chat |",
        "|---|---|---|---|",
    ]
    for cell, z in report.get("sizes", {}).items():
        lines.append(
            f"| {cell} | {' / '.join(str(v) for v in z['chat'].values())} | "
            f"{' / '.join(str(v) for v in z['long'].values())} | {z['long_trend']} |"
        )
    lines += ["", "| need (memory) | passed | turns |", "|---|---|---|"]
    lines += [f"| {k} | {v['passed']} | {v['turns']} |" for k, v in s["by_need"].items()]
    return "\n".join(lines) + "\n"


def timing(
    *, scripted: bool, pilot: bool, delay: float | None, job: float | None
) -> dict[str, float]:
    """How long the slow steps and the long job take: the plan's (each workflow's seeded
    delay as it is; the job 15 to 20 minutes, 60 to 90 seconds in the pilot, seeded), the
    scripted dry run's shorter with the same ordering, or as given."""
    rng = random.Random(f"{SEED}-job")
    if scripted:
        found = {"delay": 0.25, "job": 8.0, "follow": FOLLOW_MARGIN}
    elif pilot:
        found = {"delay": 1.0, "job": float(rng.randint(60, 90)), "follow": 600.0}
    else:
        found = {"delay": 1.0, "job": float(rng.randint(900, 1200)), "follow": 2700.0}
    return (
        found
        | ({"delay": delay} if delay is not None else {})
        | ({"job": job} if job is not None else {})
    )


async def _cell_work(
    h: Harness,
    cell: Cell,
    args: argparse.Namespace,
    tag: str,
    spend: cx.Spend,
    price: prices.Price | None,
    folders: Mapping[str, Path],
    private: Path,
    simulator: Simulator,
    flow_cells: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """One cell's conversations, those of :func:`stages_of` (the platform, the background form
    and the workflows on the run's workflow cells only)."""
    flows_here = (cell.label, cell.mode) in flow_cells
    asked = stages_of(args)
    found = stages_not_run(cell, asked, flows_here)
    for row in found:
        args.progress(row["line"])
    stages = [s for s in asked if s not in {r["conversation"] for r in found}]
    if "chat" in stages:
        found += await staged(run_chat(
            h, cell, model=args.model, scripted=args.scripted, tag=tag, spend=spend,
            price=price, folders=folders, private=private, max_steps=args.max_steps,
            run_seconds=args.timeout, limit=3 if args.pilot else None, simulator=simulator,
            preload_store=not args.no_preload,
        ))  # fmt: skip
    if "schedules" in stages:  # the schedule's turns alone, as a short chat
        found += await staged(run_chat(
            h, cell, model=args.model, scripted=args.scripted, tag=tag, spend=spend,
            price=price, folders=folders, private=private, max_steps=args.max_steps,
            run_seconds=args.timeout, limit=None, simulator=simulator, preload_store=False,
            needs=SCHEDULE_NEEDS,
        ))  # fmt: skip
    if "long" in stages:
        found += await staged(run_long(
            h, cell, model=args.model, scripted=args.scripted, tag=tag, spend=spend,
            price=price, private=private, max_steps=args.max_steps, run_seconds=args.timeout,
            folders=folders,
        ))  # fmt: skip
    if "platform" in stages and flows_here:
        found += await staged(run_platform(
            h, cell, model=args.model, scripted=args.scripted, tag=tag, spend=spend,
            price=price, private=private, max_steps=args.max_steps, run_seconds=args.timeout,
        ))  # fmt: skip
    for row in found:
        row.setdefault("max_steps", args.max_steps)
    if "background" in stages and flows_here:
        found += stamped(await staged(run_background(
            h, cell, model=args.model, scripted=args.scripted, tag=tag, spend=spend, price=price,
            folders=folders, private=private, max_steps=args.flow_max_steps,
            run_seconds=args.timeout,
        )), args.flow_max_steps)  # fmt: skip
    if "long-flow" in stages and flows_here:
        found += stamped(await staged(run_long_flow(
            h, cell, model=args.model, scripted=args.scripted, tag=tag, spend=spend,
            price=price, folders=folders, private=private, max_steps=args.flow_max_steps,
            run_seconds=args.timeout,
        )), args.flow_max_steps)  # fmt: skip
    if "flows" in stages and flows_here:
        found += stamped(await staged(run_flows(
            h, cell, model=args.model, scripted=args.scripted, tag=tag, spend=spend,
            price=price, folders=folders, private=private, max_steps=args.flow_max_steps,
            run_seconds=args.timeout,
        )), args.flow_max_steps)  # fmt: skip
    return found


#: The stages an ``OFF_ONLY`` cell runs: the chats.
CHAT_STAGES: Final = ("chat", "schedules", "long")
#: The stages only the run's workflow cells run (the pilot draws three).
FLOW_STAGES: Final = ("platform", "background", "long-flow", "flows")


def stages_not_run(cell: Cell, stages: Sequence[str], flows_here: bool) -> list[dict[str, Any]]:
    """A row for each stage asked for that ``cell`` does not run, saying the stage, the cell
    and why (its ``line``, said as the run goes); the run's summary counts them."""
    found = []
    for stage in stages:
        if cell.label in OFF_ONLY and stage not in CHAT_STAGES:
            why = "an SDK-session cell runs the chats only (chat, schedules, the long chat)"
        elif stage in FLOW_STAGES and not flows_here:
            why = "the cell is not one of the run's workflow cells"
        else:
            continue
        found.append({
            "cell": cell.name, "adapter": cell.label, "memory": cell.memory,
            "conversation": stage, "need": None, "row_kind": "stage not run", "verdict": None,
            "reason": why, "line": f"stage {stage} not run on {cell.name}: {why}",
        })  # fmt: skip
    return found


async def staged(stage: Awaitable[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """A stage of a cell's process run from a fresh child-run limit (``admission``), as a
    process of its own would start, so a cut an earlier stage's load made does not shape it;
    each row says the limit the stage found, started from and ended with."""
    found = admission.ADMISSION.limit
    admission.ADMISSION = admission.Admission(machine=admission.ADMISSION.machine)
    begun = admission.ADMISSION.limit
    rows = await stage
    ended = admission.ADMISSION.limit
    for row in rows:
        row.setdefault("child_limit_found", found)
        row.setdefault("child_limit_start", begun)
        row.setdefault("child_limit_end", ended)
    return rows


def stamped(rows: list[dict[str, Any]], max_steps: int) -> list[dict[str, Any]]:
    """Each row with the step limit its runs had (a run stopped at it fails with that reason)."""
    for row in rows:
        row.setdefault("max_steps", max_steps)
    return rows


def at_step_limit(result: Any) -> bool:
    """Whether a run ended at its step limit (``ReAct``'s note, or the run's error)."""
    said = f"{cx.said_by(result) or ''} {getattr(result, 'error', '') or ''}".lower()
    return "step limit" in said or "max_steps" in said or "max turns" in said


#: Each stage's own flag (``--<stage>-only``): given, the run is those stages alone.
ONLY: Final = {
    "chat_only": "chat", "flows_only": "flows", "background_only": "background",
    "platform_only": "platform", "long_only": "long", "long_flow_only": "long-flow",
    "schedules_only": "schedules",
}  # fmt: skip
#: The chat's schedule turns: made (and confirmed), moved, all shown, a one-off.
SCHEDULE_NEEDS: Final = frozenset(
    {"schedule", "schedule-moved", "schedules-shown", "schedule-once"}
)
#: The stages in the order a cell runs them.
STAGES: Final = ("chat", "schedules", "long", "platform", "background", "long-flow", "flows")


def stages_of(args: argparse.Namespace) -> list[str]:
    """The conversations a run has: those whose ``--<stage>-only`` flags are given (several
    may be), else all of them (the very long chat with ``--long-chat`` only)."""
    given = {stage for flag, stage in ONLY.items() if getattr(args, flag, False)}
    if getattr(args, "long_chat", False) and given:
        given.add("long")  # --long-chat adds it to whatever else is asked
    if not given:
        # the schedules' short chat is the chat's own turns: asked for alone only
        given = (
            set(STAGES) - {"schedules"} - (set() if getattr(args, "long_chat", False) else {"long"})
        )
    return [s for s in STAGES if s in given]


#: What the Claude CLI could log in with besides the route it is given: taken out of a Claude
#: cell's process, so the CLI never falls back to this machine's own login.
OTHER_LOGINS: Final = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK",
                       "CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL")  # fmt: skip


def claude_route(base: str, model: str, config: Path) -> dict[str, str]:
    """The environment a Claude cell's CLI is started with: the metering proxy's Anthropic
    route on the cell's own job (``LLM_BASE_URL``'s, ``http://host:port/<job>``), a dummy key
    (the proxy adds the real one), the model named for every slot the CLI has (the proxy
    allows that one), a config folder of the cell's own (no login of this machine's in it)
    and no traffic but the model's."""
    from urllib.parse import urlsplit

    parts = urlsplit(base)
    job = job_of(base)
    if not parts.scheme or not parts.netloc or not job:
        raise RuntimeError(
            f"did not run: no metering proxy route for the Claude CLI in LLM_BASE_URL {base!r}"
        )
    config.mkdir(parents=True, exist_ok=True)
    return {
        "ANTHROPIC_BASE_URL": f"{parts.scheme}://{parts.netloc}/{job}", "ANTHROPIC_API_KEY": "dummy",
        "ANTHROPIC_MODEL": model, "ANTHROPIC_SMALL_FAST_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model, "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model, "CLAUDE_CONFIG_DIR": str(config),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1",
        "DISABLE_AUTOUPDATER": "1", "DISABLE_ERROR_REPORTING": "1",
    }  # fmt: skip


def claude_model(args: argparse.Namespace) -> str:
    """The model a Claude cell's CLI is told for every slot: ``--model`` (or
    ``TRELLIS_BENCH_MODEL``); ``scripted`` for the scripted CLI given none. Never a default
    of the code's: a priced cell given no model does not run."""
    if args.model:
        return str(args.model)
    if args.scripted:
        return "scripted"
    raise RuntimeError(
        "did not run: the Claude CLI needs a model: give --model (or TRELLIS_BENCH_MODEL)"
    )


def routed(environ: dict[str, str], route: Mapping[str, str]) -> None:
    """``environ`` (a Claude cell's process's) with every other login taken out and ``route``
    put in: the CLI it starts inherits it."""
    for name in OTHER_LOGINS:
        environ.pop(name, None)
    environ.update(route)


def preload_of(memory: bool, args: argparse.Namespace) -> str | None:
    """What a cell's chat starts with in memory: the 300 statements loaded here, a store loaded
    before (``--tag`` with ``--no-preload``: that tag's user, in the tenant of the cell's key),
    or nothing. Memory off: ``None``."""
    if not memory or "chat" not in stages_of(args):  # memory off, or no chat in this run
        return None
    if args.no_preload:
        return f"preloaded before, tag {args.tag}" if args.tag else "none"
    return f"loaded here ({PRELOAD} statements)"


async def bench(args: argparse.Namespace) -> dict[str, Any]:
    """Every cell's chat and workflows, scored; the results file written as it goes."""
    rejected, accepted = fr.self_check()
    if rejected[0] != rejected[1] or accepted[0] != accepted[1]:
        raise SystemExit(f"the scorer fails its own decoys ({rejected}, {accepted}): no run")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = Path(args.root).resolve()
    private = Path(args.private).resolve()
    private.mkdir(parents=True, exist_ok=True)
    (private / "sessions").mkdir(exist_ok=True)
    model_name = "scripted" if args.scripted else args.model
    price = (
        None
        if args.scripted
        else (prices.PRICES.get(args.price) if args.price else prices.price_of(model_name))
    )
    if args.max_usd is not None and price is None and not args.scripted:
        raise SystemExit(f"--max-usd needs a price: {model_name} is not in benchmark.cost.prices")
    spend = cx.Spend(price, args.max_usd)
    TIMING.update(timing(scripted=args.scripted, pilot=args.pilot, delay=args.delay_scale,
                         job=args.job_seconds))  # fmt: skip
    label, _, mode = args.only.partition(":")
    cells = [(label, mode)]
    flow_cells = set() if args.no_flows else set(cells)
    simulator = Simulator(reword=None, given=read_messages(args.messages))
    rows: list[dict[str, Any]] = []
    done: list[dict[str, Any]] = []
    folders_report: dict[str, Any] = {}
    leaked = False
    every = expected_values(chat_world(), flow_world())
    saves = out.with_suffix(".jsonl")
    saves.write_text("")
    h = runner.harness(memory=True)
    # what this process was started with: the proxy job its agent calls, and the endpoint the
    # harness tells memory for its agents (the same route: memory's spend is on the same job)
    endpoint = h.model_gateway.endpoint(args.model)
    started_with = {
        "LLM_BASE_URL": os.environ.get("LLM_BASE_URL"), "job": job_of(os.environ.get("LLM_BASE_URL", "")),
        "memory_endpoint": getattr(endpoint, "base_url", None),
    }  # fmt: skip
    try:
        for index, (adapter, mode) in [(args.index, cells[0])]:
            framework, variant = built(adapter)
            cell = Cell(
                framework, mode != "off", index, cell_root(base, index), mode=mode, variant=variant
            )
            folders = enter(cell)
            h.wrap = guarded_wrap(type(h).wrap.__get__(h), cell)  # type: ignore[method-assign]
            tag = args.tag or uuid.uuid4().hex[:6]
            route_error = None
            if (
                adapter == "claude"
            ):  # the CLI calls its model itself: through the proxy, or not at all
                try:
                    routed(os.environ, claude_route(os.environ.get("LLM_BASE_URL", ""),  # type: ignore[arg-type]
                                                    claude_model(args), private / "claude-config"))  # fmt: skip
                except RuntimeError as exc:
                    if not args.scripted:
                        route_error = str(exc)
            preload_note = preload_of(cell.memory, args)
            began = time.monotonic()
            if args.preload_only:  # the preload of one memory-on cell, alone: its cost measured
                return await preloaded(h, args, tag, out)
            try:
                if route_error is not None:
                    raise RuntimeError(route_error)
                if spend.reached:
                    raise cx.SpendCapReached(f"spend cap ${spend.cap} reached before {cell.name}")
                naming = (
                    plain_names()
                    if args.scripted and framework == "openai"
                    else contextlib.nullcontext()
                )
                with naming:
                    found = await _cell_work(
                        h, cell, args, tag, spend, price, folders, private, simulator, flow_cells
                    )
            except cx.SpendCapReached as exc:
                cell.error, found = str(exc), []
            except Exception as exc:  # an adapter that cannot start: reported, not worked around
                cell.started, cell.error, found = False, f"{type(exc).__name__}: {exc}"[:500], []
            finally:
                if args.scripted:  # a scripted OpenAI cell's endpoint is its own
                    os.environ.pop("LLM_BASE_URL", None)
                    os.environ.pop("LLM_API_KEY", None)
            cell.seconds = round(time.monotonic() - began, 2)
            rows += found
            with saves.open("a") as fh:
                fh.writelines(json.dumps(x, default=str) + "\n" for x in found)
            folders_report[cell.name] = listed(cell.root, every)
            done.append({"cell": cell.name, "started": cell.started, "error": cell.error,
                         "seconds": cell.seconds, "offered": cell.offered,
                         "started_with": started_with, "tag": tag, "preload": preload_note,
                         "memory_told": dict(TOLD)})  # fmt: skip
            args.progress(f"{cell.name:<24} {sum(bool(r.get('verdict')) for r in found)}/"
                          f"{sum(r.get('verdict') is not None for r in found)} {cell.seconds}s ${spend.usd:.4f}"
                          + (f"  {cell.error}" if cell.error else ""))  # fmt: skip
            if (
                any(r.get("need") == "privacy" and r.get("verdict") is False for r in found)
                and not args.scripted
            ):
                leaked = True  # the plan's stop rule: one privacy leak stops the run
                break
            if spend.reached:
                break
    finally:
        try:
            await h.aclose()
        except Exception as exc:  # the harness's own shutdown failing: said, the rows stand
            closed_with = f"{type(exc).__name__}: {exc}"[:300]
            args.progress(f"the harness's close raised {closed_with}")
            for d in done:
                d["closed_with"] = closed_with
        if args.scripted:
            await cx.scripted_detached()
    report = {
        "suite": "freeconv", "model": model_name, "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "max_usd": args.max_usd, "pilot": args.pilot,
        "scorer": {"rejected": f"{rejected[0]} of {rejected[1]}", "accepted": f"{accepted[0]} of {accepted[1]}"},
        "cells": done, "summary": summary(rows), "sizes": sizes(rows),
        "owner": owner_report(rows, done), "leaked": leaked,
    }  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str))
    out.with_suffix(".md").write_text(markdown(report) + owner_markdown(report["owner"]))
    Path(f"{out}.folders.json").write_text(json.dumps(folders_report, indent=2))
    return report


# --------------------------------------------------------------------------- side by side
#: The flags a cell's own process is given as the launcher was (everything but what picks the
#: cells, the outputs and the side-by-side count).
PASSED: Final = (
    "model",
    "price",
    "max_steps",
    "flow_max_steps",
    "timeout",
    "root",
    "delay_scale",
    "job_seconds",
)
SWITCHES: Final = (
    "scripted",
    "pilot",
    "chat_only",
    "flows_only",
    "background_only",
    "long_flow_only",
    "schedules_only",
    "platform_only",
    "long_chat",
    "long_only",
)
#: The exit code a cell's process ends with when its privacy decoy leaked (the plan's stop
#: rule): the launcher ends every other cell's process.
LEAKED: Final = 3
#: The exit code of a run in which a cell errored or wrote nothing (its rows are not a pass).
ERRORED: Final = 4
#: Where a cell's own key is read from when each cell has a tenant of its own (``nn`` its
#: index, from 01): the launcher gives it to the cell's process as its ``TRELLIS_API_KEY``.
CELL_KEY: Final = "FREECONV_KEY_{n:02d}"


def cell_argv(args: argparse.Namespace, label: str, mode: str, index: int, out: Path,
              private: Path, flows: bool, share: float | None = None) -> list[str]:  # fmt: skip
    """The command line of one cell's own process (``share``: its part of ``--max-usd``)."""
    argv = [sys.executable, "-m", "benchmark.cost.freeconv", "--only", f"{label}:{mode}",
            "--index", str(index), "--out", str(out), "--private", str(private)]  # fmt: skip
    if share is not None:
        argv += ["--max-usd", f"{share:.6f}"]
    if getattr(args, "messages", None):
        argv += ["--messages", str(args.messages)]
    for name in PASSED:
        value = getattr(args, name)
        if value is not None:
            argv += [f"--{name.replace('_', '-')}", str(value)]
    argv += [f"--{name.replace('_', '-')}" for name in SWITCHES if getattr(args, name)]
    given = preloaded_cell(getattr(args, "preloaded", None))
    if given is not None and given[0] == (label, mode):  # the store loaded before: its tag
        argv += ["--tag", given[1], "--no-preload"]
    elif mode == "on" and not getattr(args, "preload", False):
        argv += ["--no-preload"]
    return argv + ([] if flows else ["--no-flows"])


def preloaded_cell(given: str | None) -> tuple[tuple[str, str], str] | None:
    """``--preloaded <adapter>:on=<tag>``: the cell that runs on a store loaded before, and
    that store's tag (its user ``maya-<tag>-desk-chat``, its agent ``desk-<tag>-chat``)."""
    if not given:
        return None
    cell, _, tag = given.partition("=")
    label, _, mode = cell.partition(":")
    if mode != "on" or not tag.strip() or not label.strip():
        raise ValueError(f"--preloaded wants <adapter>:on=<tag>, not {given!r}")
    return (label.strip(), mode), tag.strip()


def cell_key(args: argparse.Namespace, label: str, mode: str, index: int,
             environ: Mapping[str, str]) -> str | None:  # fmt: skip
    """The ``TRELLIS_API_KEY`` a cell's process is given: ``FREECONV_KEY_<nn>`` where it is
    set, except for the ``--preloaded`` cell, which keeps the launcher's own key (the tenant
    that holds the store loaded before); ``None``: the launcher's own."""
    given = preloaded_cell(getattr(args, "preloaded", None))
    if given is not None and given[0] == (label, mode):
        return None
    return environ.get(CELL_KEY.format(n=index + 1))


def _load() -> list[float] | None:
    """The machine's load average over 1, 5 and 15 minutes."""
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def _tree(pid: int) -> list[int]:
    """``pid`` and every process under it (from /proc)."""
    parents: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            parents.setdefault(int(fields[1]), []).append(int(entry.name))
    found, todo = [], [pid]
    while todo:
        p = todo.pop()
        found.append(p)
        todo += parents.get(p, [])
    return found


def _rss(pids: Sequence[int]) -> int:
    """The resident memory of ``pids``, in bytes."""
    total = 0
    for p in pids:
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
        except OSError:
            continue
    return total


def _size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


async def launched(args: argparse.Namespace) -> dict[str, Any]:
    """Every cell in a process of its own, ``--parallel`` side by side (``1``: one after
    another), then their rows merged into the one report. Each cell's process has its own
    index (its folder, the runner's files, its scripted CLI's keyed scripts and sessions), its
    users, chats and agent ids (a tag of its own), its in-process run store, its MCP server
    and page server on ports of its own, and, where ``FREECONV_KEY_<nn>`` is set, a tenant of
    its own. Each takes ``--max-usd`` as its own share of the cap; a refused call ends that
    process and is reported, never retried."""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cells_dir = Path(f"{out}.cells")
    cells_dir.mkdir(parents=True, exist_ok=True)
    private = Path(args.private).resolve()
    adapters = [a.strip() for a in args.adapters.split(",") if a.strip()]
    modes = {"on": ["on"], "off": ["off"], "both": ["on", "off"]}[args.memory]
    cells = cells_of(adapters, modes)
    flow_cells = pilot_flow_cells(cells) if args.pilot else set(cells)
    gate = asyncio.Semaphore(max(1, args.parallel))
    # memory-on cells share the one memory service: at most this many of them at once
    gate_on = asyncio.Semaphore(max(1, getattr(args, "parallel_memory", None) or args.parallel))
    measured: list[dict[str, Any]] = []
    share = None if args.max_usd is None else args.max_usd / len(cells)  # the total, shared
    if not args.scripted:
        args.messages = await reworded_once(args, private)
    procs: dict[int, Any] = {}
    stopped: list[str] = []
    # the proxy's ledger as the run began: its spend is what each job adds from here
    args.ledger_start = ledger_of(os.environ.get("LLM_BASE_URL", "")) if args.jobs else {}

    async def one(index: int, label: str, mode: str) -> None:
        own = cells_dir / f"{index:02d}"
        argv = cell_argv(
            args, label, mode, index, own, private / f"{index:02d}", (label, mode) in flow_cells,
            share,
        )  # fmt: skip
        env = dict(os.environ)
        if (key := cell_key(args, label, mode, index, os.environ)) is not None:
            env["TRELLIS_API_KEY"] = key
        if args.jobs:  # the cell's own job on the metering proxy (scripted: set, never called)
            env["LLM_BASE_URL"] = job_url(
                os.environ.get("LLM_BASE_URL", ""), f"{args.jobs}-{index + 1:02d}"
            )
        async with gate_on if mode == "on" else contextlib.nullcontext(), gate:
            if stopped:  # the run was stopped: a leak elsewhere
                measured.append({"cell": f"{label}/memory-{mode}", "index": index, "exit": None,
                                 "seconds": 0, "peak_rss_mb": 0, "written_mb": 0, "not_started": stopped[0]})  # fmt: skip
                return
            began = time.monotonic()
            load_start = _load()
            with Path(f"{own}.log").open("w") as log:
                proc = procs[index] = await asyncio.create_subprocess_exec(
                    *argv, env=env, stdout=log, stderr=log
                )
                peak = 0
                while proc.returncode is None:
                    peak = max(peak, _rss(_tree(proc.pid)))
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), 1.0)
            if proc.returncode == LEAKED and not stopped:  # the plan's stop rule: end the others
                stopped.append(f"stopped: the privacy decoy leaked in {label}/memory-{mode}")
                for other, running in procs.items():
                    if other != index and running.returncode is None:
                        running.terminate()
            measured.append({
                "cell": f"{label}/memory-{mode}", "index": index, "exit": proc.returncode,
                "seconds": round(time.monotonic() - began, 1), "peak_rss_mb": round(peak / 2**20),
                # the machine's load (1, 5, 15 minutes) as the cell began and ended: a slow
                # cell told from a busy machine
                "load_start": load_start, "load_end": _load(),
                "written_mb": round((_size(cell_root(Path(args.root).resolve(), index).parent)
                                     + _size(private / f"{index:02d}")
                                     + sum(_size(p) for p in cells_dir.glob(f"{index:02d}.*"))) / 2**20, 1),
            })  # fmt: skip
            args.progress(f"{label}/memory-{mode:<4} exit {proc.returncode} {measured[-1]['seconds']}s "
                          f"peak {measured[-1]['peak_rss_mb']} MB")  # fmt: skip

    await asyncio.gather(*(one(cell_index(label, mode), label, mode) for label, mode in cells))
    return merged(out, cells_dir, [cell_index(label, mode) for label, mode in cells], measured,
                  args, stopped)  # fmt: skip


def job_url(base: str, job: str) -> str:
    """``base`` (``http://host:port/<job>/v1``) with the job ``job`` in its first path part."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(base)
    return urlunsplit((parts.scheme, parts.netloc, f"/{job}/v1", "", ""))


def ledger_of(base: str) -> dict[str, Any]:
    """The metering proxy's ledger (``GET /_ledger``), by job; empty where it cannot be read."""
    from urllib.parse import urlsplit

    import httpx

    parts = urlsplit(base)
    try:
        found = httpx.get(f"{parts.scheme}://{parts.netloc}/_ledger", timeout=10).json()
    except Exception:  # no proxy (a scripted run): no ledger
        return {}
    return dict(found.get("spent") or found)


def spend_table(rows: Sequence[Mapping[str, Any]], measured: Sequence[Mapping[str, Any]],
                jobs: str | None, base: str, start: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Per cell: its job's spend in the proxy's ledger, the agent's share from its rows and
    memory's as the ledger less that (memory calls the agent's endpoint, so the same job)."""
    if not jobs:
        return []
    ledger = ledger_of(base)
    table = []
    for m in measured:
        job = f"{jobs}-{m['index'] + 1:02d}"
        # this run's: the job's total now less its total as the run began
        spent = float((ledger.get(job) or {}).get("usd") or 0.0) - float(
            ((start or {}).get(job) or {}).get("usd") or 0.0
        )
        agent = round(sum(float(r.get("usd") or 0) for r in rows if r.get("cell") == m["cell"]), 6)
        table.append({"cell": m["cell"], "job": job, "ledger_usd": round(spent, 6), "agent_usd": agent,
                      "memory_usd": round(spent - agent, 6)})  # fmt: skip
    return table


def merged(out: Path, cells_dir: Path, count: int | Sequence[int], measured: list[dict[str, Any]],
           args: argparse.Namespace, stopped: Sequence[str] = ()) -> dict[str, Any]:  # fmt: skip
    """The cells' files merged into the one report: their rows, their cells, their folders. A
    cell whose process exited non-zero or wrote no rows stands as "did not run", with its exit
    code and the last lines of its log."""
    rows: list[dict[str, Any]] = []
    done: list[dict[str, Any]] = []
    folders: dict[str, Any] = {}
    for n in count if not isinstance(count, int) else range(count):
        own = cells_dir / f"{n:02d}"
        if own.with_suffix(".jsonl").exists():
            rows += [
                json.loads(x)
                for x in own.with_suffix(".jsonl").read_text().splitlines()
                if x.strip()
            ]
        if own.with_suffix(".json").exists():
            done += json.loads(own.with_suffix(".json").read_text()).get("cells", [])
        if Path(f"{own}.folders.json").exists():
            folders |= json.loads(Path(f"{own}.folders.json").read_text())
        ran = next((m for m in measured if m["index"] == n), None)
        wrote = own.with_suffix(".jsonl").exists() and own.with_suffix(".jsonl").stat().st_size > 0
        if ran is not None and (ran.get("exit") not in (0, None) or not wrote):
            log = Path(f"{own}.log")
            tail = log.read_text(errors="ignore").splitlines()[-8:] if log.exists() else []
            own_error = next(
                (c.get("error") for c in done if c["cell"] == ran["cell"] and c.get("error")), None
            )
            done = [c for c in done if c["cell"] != ran["cell"]] + [{
                "cell": ran["cell"], "started": False, "did_not_run": True, "exit": ran.get("exit"),
                "error": ran.get("not_started") or own_error or "\n".join(tail),
                "seconds": ran.get("seconds"),
            }]  # fmt: skip
    rejected, accepted = fr.self_check()
    report = {
        "suite": "freeconv", "model": "scripted" if args.scripted else args.model,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"), "max_usd": args.max_usd, "pilot": args.pilot,
        "parallel": args.parallel, "preloaded": getattr(args, "preloaded", None),
        "preload": bool(getattr(args, "preload", False)),
        "scorer": {"rejected": f"{rejected[0]} of {rejected[1]}", "accepted": f"{accepted[0]} of {accepted[1]}"},
        "cells": sorted(done, key=lambda c: c["cell"]), "processes": sorted(measured, key=lambda m: m["index"]),
        "summary": summary(rows), "sizes": sizes(rows), "owner": owner_report(rows, done),
        "latency": latency(rows),
        "stopped": list(stopped),
        # a cell that errored or wrote nothing: never an empty success
        "errored": [{"cell": c["cell"], "error": c.get("error")} for c in done
                    if c.get("error") or c.get("did_not_run")],
        "spend": spend_table(rows, measured, args.jobs, os.environ.get("LLM_BASE_URL", ""),
                             getattr(args, "ledger_start", None)),
    }  # fmt: skip
    out.with_suffix(".jsonl").write_text("".join(json.dumps(x, default=str) + "\n" for x in rows))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str))
    out.with_suffix(".md").write_text(markdown(report) + owner_markdown(report["owner"]))
    Path(f"{out}.folders.json").write_text(json.dumps(folders, indent=2))
    return report


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    env = os.environ.get
    p = argparse.ArgumentParser(prog="python -m benchmark.cost.freeconv", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument(
        "--model", default=env("TRELLIS_BENCH_MODEL"), help="the model on the LLM_* endpoint"
    )
    p.add_argument("--scripted", action="store_true", help="the repo's scripted model, no endpoint")
    p.add_argument(
        "--adapters", default=",".join(SET_ADAPTERS), help=f"of {', '.join(SET_ADAPTERS)}"
    )
    p.add_argument("--memory", choices=("on", "off", "both"), default="both")
    p.add_argument(
        "--pilot",
        action="store_true",
        help="the plan's pilot: 3 chat turns a cell, workflows on 3 cells",
    )
    p.add_argument("--chat-only", action="store_true", help="the chat only (stages 1 and 2)")
    p.add_argument(
        "--flows-only", action="store_true", help="the workflows across chats only (stage 3)"
    )
    p.add_argument(
        "--background-only",
        action="store_true",
        help="the same-chat background form only (stage 4)",
    )
    p.add_argument(
        "--long-flow-only",
        action="store_true",
        help="the 24-step workflow in one run only (stage 5)",
    )
    p.add_argument(
        "--schedules-only",
        action="store_true",
        help="the chat's schedule turns alone (made and confirmed, moved, all shown, a one-off)",
    )
    p.add_argument("--platform-only", action="store_true", help="the platform turns only (stage 6)")
    p.add_argument("--long-only", action="store_true", help="the very long chat only (stage 7)")
    p.add_argument(
        "--long-chat",
        action="store_true",
        help="also the very long chat (64 turns, scored, each request's size): stage 2",
    )
    p.add_argument(
        "--max-usd", type=float, default=None, help="stop once the run spent this many US dollars"
    )
    p.add_argument(
        "--price", default=None, help="price the tokens as this benchmark.cost.prices model"
    )
    p.add_argument(
        "--delay-scale",
        type=float,
        default=None,
        help="scale the workflows' slow steps (default: 1; 0.25 with --scripted)",
    )
    p.add_argument(
        "--job-seconds",
        type=float,
        default=None,
        help="the long job's seconds (default: the plan's, seeded; 8 with --scripted)",
    )
    p.add_argument("--max-steps", type=int, default=12, help="a chat run's step limit")
    p.add_argument(
        "--flow-max-steps",
        type=int,
        default=40,
        help="the step limit of the workflows' and the background form's runs (one run does "
        "three workflows of five steps each, or one of 24: what a deployment sets for them)",
    )
    p.add_argument("--timeout", type=float, default=300.0, help="seconds per run")
    p.add_argument(
        "--root",
        default=str(Path(os.environ.get("TMPDIR") or "/tmp") / "desk-work"),
        help="where each cell's project folder is made",
    )
    p.add_argument(
        "--private",
        default="build/freeconv-private",
        help="the runner's own files (the scripted CLI's keyed scripts): no agent reads them",
    )
    p.add_argument("--out", default="build/freeconv")
    p.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="cells side by side, each a process of its own (1: one after another)",
    )
    p.add_argument(
        "--parallel-memory",
        type=int,
        default=None,
        help="of those, memory-on cells at once (the memory service is one; default: --parallel)",
    )
    p.add_argument("--only", default=None, help=argparse.SUPPRESS)  # a cell's own process
    p.add_argument("--index", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--no-flows", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--preload-only",
        action="store_true",
        help="with --only <adapter>:on: only the preload of that cell, its cost measured",
    )
    p.add_argument(
        "--preload-wait",
        type=float,
        default=1800.0,
        help="seconds the preload's memory jobs are waited for at most",
    )
    p.add_argument("--messages", default=None, help=argparse.SUPPRESS)  # the reworded messages
    p.add_argument(
        "--tag",
        default=None,
        help="a cell's own process: run on this tag (its user and agent ids), not a new one",
    )
    p.add_argument(
        "--no-preload",
        action="store_true",
        help="a cell's own process: its memory-on chat starts without loading the 300 statements",
    )
    p.add_argument(
        "--preloaded",
        default=None,
        help="<adapter>:on=<tag>: that cell runs on the store loaded before under <tag>, in the "
        "tenant of the launcher's own TRELLIS_API_KEY, and loads nothing",
    )
    p.add_argument(
        "--preload",
        action="store_true",
        help="the other memory-on cells load the 300 statements first (default: they start empty)",
    )
    p.add_argument(
        "--jobs",
        default=None,
        help="the metering proxy's job prefix: cell n runs on the job <prefix>-<nn> "
        "(its LLM_BASE_URL), the rewording on <prefix>-sim",
    )
    args = p.parse_args(argv)
    if not args.scripted and not args.model:
        p.error("no model: --model (or TRELLIS_BENCH_MODEL), or --scripted")
    unknown = [a for a in args.adapters.split(",") if a.strip() and a.strip() not in SET_ADAPTERS]
    if unknown:
        p.error(f"unknown adapters {unknown}")
    try:
        given = preloaded_cell(args.preloaded)
    except ValueError as exc:
        p.error(str(exc))
    if given is not None and given[0][0] not in SET_ADAPTERS:
        p.error(f"--preloaded names no adapter of the set: {given[0][0]}")
    args.progress = print
    return args


def rebuilt(out: Path) -> dict[str, Any]:
    """A run's report written again from its results file (``<out>.jsonl``) and its cells
    (``<out>.json``): the report's shape, without running a turn."""
    rows = [
        json.loads(line)
        for line in out.with_suffix(".jsonl").read_text().splitlines()
        if line.strip()
    ]
    report = json.loads(out.with_suffix(".json").read_text())
    report |= {
        "summary": summary(rows),
        "sizes": sizes(rows),
        "owner": owner_report(rows, report["cells"]),
        "latency": latency(rows),
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str))
    out.with_suffix(".md").write_text(markdown(report) + owner_markdown(report["owner"]))
    return report


def _dumps_tasks_on_usr1() -> None:
    """``kill -USR1 <pid>`` writes every asyncio task's stack to stderr (the cell's log): where
    a cell's process waits, without stopping it."""
    import signal

    def dump() -> None:
        for task in asyncio.all_tasks():
            sys.stderr.write(f"--- {task.get_name()}\n")
            awaited: Any = task.get_coro()
            while awaited is not None:  # down the chain of awaits
                frame = getattr(awaited, "cr_frame", None) or getattr(awaited, "ag_frame", None)
                if frame is not None:
                    sys.stderr.write(
                        f"  {frame.f_code.co_filename}:{frame.f_lineno} {frame.f_code.co_name}\n"
                    )
                awaited = getattr(awaited, "cr_await", None) or getattr(awaited, "ag_await", None)
            sys.stderr.write(f"  waits on {getattr(task, '_fut_waiter', None)!r}\n"[:400])
        sys.stderr.flush()

    with contextlib.suppress(NotImplementedError, RuntimeError):
        asyncio.get_running_loop().add_signal_handler(signal.SIGUSR1, dump)


async def _cell(args: argparse.Namespace) -> dict[str, Any]:
    _dumps_tasks_on_usr1()
    logging.getLogger("trellis.run").addHandler(FigureChecks())
    cx.record_memory_calls()
    return await bench(args)


def main(argv: Sequence[str] | None = None) -> int:
    given = list(sys.argv[1:] if argv is None else argv)
    if given[:1] == ["--report"]:
        sys.stdout.write(markdown(rebuilt(Path(given[1]))))
        return 0
    args = arguments(argv)
    report = asyncio.run(_cell(args) if args.only else launched(args))
    if report.get("preload_only"):
        return 0
    sys.stdout.write(markdown(report))
    if report.get("leaked"):
        return LEAKED
    return (
        ERRORED
        if report.get("errored") or any(c.get("error") for c in report.get("cells", []))
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
