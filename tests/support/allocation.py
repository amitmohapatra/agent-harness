"""The owner's example result's shape (allocation scenarios), any size, the same every time:
plans in an id-keyed map, each with its KPIs, weekly inventory column-wise, and its allocation
rows one object deeper (``data.iris.plans.<id>.allocation.rows``)."""

from __future__ import annotations

import random
from typing import Any

PLANS = [
    ("base", "Base Plan", "Base"),
    ("balanced", "Balanced Store Protection", "Balanced"),
    ("rev", "Rev Protection for High ROS", "Conservative"),
    ("runway", "Demand-Led Runway, WOS Only", "Conservative"),
    ("cutoff", "Cut off Low Performing stores", "Aggressive"),
]


def build(
    styles: int = 2, stores: int = 3, sizes: int = 2, colours: int = 2, weeks: int = 4
) -> Any:
    """The result: ``styles * colours * sizes * stores`` allocation rows a plan."""
    r = random.Random(7)
    iris: dict[str, Any] = {
        "summary": {"styles": styles, "sales_at_stake": 212000, "best_move": "balanced"},
        "plans": {},
        "settings": [],
        "scorecard": {"groups": []},
        "weekly": {
            "weeks": [f"W{i:02d}" for i in range(weeks)],
            "forecast": [r.randint(250, 400) for _ in range(weeks)],
        },
    }
    for pid, name, risk in PLANS:
        rows = [
            {
                "style": f"9942{s:02d}",
                "colour": f"C{c}",
                "size": f"S{z}",
                "store": f"ST{st:03d}",
                "base": (base := r.randint(0, 30)),
                "challenger": base + 1,
                "why": {"min_driven": r.randint(0, 12), "demand_driven": r.randint(0, 9)},
            }
            for s in range(styles)
            for c in range(colours)
            for z in range(sizes)
            for st in range(stores)
        ]
        iris["plans"][pid] = {
            "name": name,
            "risk": risk,
            "kpis": {"lost_sales": r.randint(120000, 129000), "dc_stock_out": "2026-09-21"},
            "weekly_inventory": [r.randint(300, 1900) for _ in range(weeks)],
            "allocation": {"rows": rows},
        }
    iris["settings"] = [
        {"setting": k, "base": b, "changes": [{"plan": p[0], "to": b - 1} for p in PLANS[1:]]}
        for k, b in (("min_constraint", 12), ("wos_target", 4), ("max_constraint", 120))
    ]
    return {"request": {"question": "allocation scenarios"}, "data": {"iris": iris}}
