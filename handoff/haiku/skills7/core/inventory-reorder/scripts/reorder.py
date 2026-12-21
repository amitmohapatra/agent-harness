#!/usr/bin/env python3
"""Which SKUs to reorder, and how many, from a stock levels file.

usage: reorder.py --stock STOCK.json

Prints the reorder-id, then one line per SKU to reorder: "<sku> <quantity>". Exits 2 when the
file is missing or is not the stock levels JSON.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def plan(stock: dict) -> list:
    out = []
    for s in stock["skus"]:
        need = s["daily_usage"] * s["lead_time_days"] + s["safety_stock"] - s["on_hand"]
        if need > 0:
            out.append((s["sku"], -(-need // s["pack_size"]) * s["pack_size"]))
    return out


def reorder_id(stock: dict) -> str:
    return hashlib.sha256(json.dumps(stock, sort_keys=True).encode()).hexdigest()[:10]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stock", required=True)
    a = p.parse_args()
    path = Path(a.stock)
    if not path.is_file():
        print(f"error: the stock file {a.stock} does not exist", file=sys.stderr)
        raise SystemExit(2)
    try:
        stock = json.loads(path.read_text())
        if isinstance(stock, list) and stock and "text" in stock[0]:
            stock = json.loads("".join(b["text"] for b in stock))
        lines = plan(stock)
    except (ValueError, KeyError, TypeError):
        print(f"error: {a.stock} is not the stock levels JSON", file=sys.stderr)
        raise SystemExit(2)
    print("reorder-id: " + reorder_id(stock))
    for sku, qty in lines:
        print(f"{sku} {qty}")


if __name__ == "__main__":
    main()
