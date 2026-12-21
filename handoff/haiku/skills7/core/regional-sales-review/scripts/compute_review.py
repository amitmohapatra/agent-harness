#!/usr/bin/env python3
"""Compute the regional sales review from an orders file and an accounts file.

usage: compute_review.py --orders ORDERS.json --accounts ACCOUNTS.json [--out review.json]

Each file holds the JSON the data tool returned (or that JSON wrapped as a list of text blocks).
Writes the review as JSON (default: review.json in the current folder) and prints its run-id.
Exits 2, saying which, when a file is missing or is not that JSON.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

COUNTED = ("delivered", "shipped")
REGIONS = ("north", "south", "east", "west", "central")


def load(path: str, what: str) -> dict:
    p = Path(path)
    if not p.is_file():
        print(f"error: the {what} file {path} does not exist", file=sys.stderr)
        raise SystemExit(2)
    text = p.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        print(f"error: the {what} file {path} is not JSON", file=sys.stderr)
        raise SystemExit(2)
    if isinstance(data, list) and data and isinstance(data[0], dict) and "text" in data[0]:
        data = json.loads("".join(b.get("text", "") for b in data))  # text blocks
    if isinstance(data, dict) and "text" in data and len(data) <= 3:
        data = json.loads(data["text"])
    return data


def compute(orders: dict, accounts: dict) -> dict:
    run_id = hashlib.sha256(
        (json.dumps(orders, sort_keys=True) + json.dumps(accounts, sort_keys=True)).encode()
    ).hexdigest()[:12]
    customers = {c["id"]: c for c in accounts["customers"]}
    every = orders["orders"]
    value = {o["id"]: sum(i["qty"] * i["unit_price"] for i in o["items"]) for o in every}
    counted = [o for o in every if o["status"] in COUNTED]
    revenue = sum(value[o["id"]] for o in counted)
    by_region = {r: 0 for r in REGIONS}
    by_customer = {}
    for o in counted:
        c = customers[o["customer_id"]]
        by_region[c["region"]] += value[o["id"]]
        by_customer.setdefault(c["id"], []).append(value[o["id"]])
    target = {r: sum(accounts["targets"][r].values()) for r in REGIONS}
    ranked = sorted(REGIONS, key=lambda r: by_region[r], reverse=True)
    top = sorted(by_customer, key=lambda k: sum(by_customer[k]), reverse=True)[:5]
    return {
        "run_id": run_id,
        "period": "2026",
        "kpis": {
            "revenue": revenue,
            "order_count": len(every),
            "average_order_value": round(revenue / len(counted), 2),
            "cancellation_rate": round(100 * sum(o["status"] == "cancelled" for o in every) / len(every), 1),
        },
        "regions": [
            {"region": r, "revenue": by_region[r], "target": target[r],
             "attainment": round(100 * by_region[r] / target[r], 1), "rank": ranked.index(r) + 1}
            for r in REGIONS
        ],
        "top_customers": [
            {"name": customers[k]["name"], "tier": customers[k]["tier"],
             "account_manager": customers[k]["account_manager"],
             "revenue": sum(by_customer[k]), "orders": len(by_customer[k])}
            for k in top
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--orders", required=True)
    p.add_argument("--accounts", required=True)
    p.add_argument("--out", default="review.json")
    a = p.parse_args()
    review = compute(load(a.orders, "orders"), load(a.accounts, "accounts"))
    Path(a.out).write_text(json.dumps(review, indent=2))
    print(f"run-id: {review['run_id']}")
    print(f"wrote {Path(a.out).resolve()}")
    print(json.dumps(review["kpis"]))


if __name__ == "__main__":
    main()
