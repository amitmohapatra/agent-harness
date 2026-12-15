"""The owner's data shape, small and deterministic: allocation scenarios of a season, as the
company's backend returns them (``build``). Each plan of an id-keyed map holds its KPIs, a
column-wise weekly series and its allocation rows one object deep (``plans.<id>.allocation.
rows``); ``lifted=True`` moves those rows up a level (``plans.<id>.rows``), the shape a
nested result's child table is read from today (the control).

Ported from the end-to-end runner's ``gen.py`` (``/home/user/a2a-scratch/uitest``)."""

from __future__ import annotations

import random
from typing import Any, Final

PLANS: Final = (
    ("base", "Base Plan", "Base"),
    ("balanced", "Balanced Store Protection", "Balanced"),
    ("rev", "Rev Protection for High ROS", "Conservative"),
    ("runway", "Demand-Led Runway, WOS Only", "Conservative"),
    ("cutoff", "Cut off Low Performing stores", "Aggressive"),
)


def build(
    styles: int = 6, stores: int = 6, *, lifted: bool = False, seed: int = 7
) -> dict[str, Any]:
    """A season's allocation scenarios: ``styles`` x 2 colours x 3 sizes x ``stores`` rows a
    plan (the default: 216 rows a plan, 1,080 in all, about 137,000 characters of JSON)."""
    r = random.Random(seed)
    weeks = 6
    plans: dict[str, Any] = {}
    for pid, name, risk in PLANS:
        rows = [
            _row(r, s, c, z, st)
            for s in range(styles)
            for c in range(2)
            for z in range(3)
            for st in range(stores)
        ]
        plan: dict[str, Any] = {
            "name": name,
            "risk": risk,
            "kpis": {"lost_sales": r.randint(120000, 129000), "in_stock_pct": 93.5},
            "weekly_inventory": [r.randint(300, 1900) for _ in range(weeks)],
        }
        plan.update({"rows": rows} if lifted else {"allocation": {"rows": rows}})
        plans[pid] = plan
    return {
        "request": {"question": "allocation scenarios", "dc_pool": "WA1010"},
        "data": {
            "iris": {
                "summary": {"styles": styles, "sales_at_stake": 212000, "best_move": "balanced"},
                "plans": plans,
                "weekly": {"weeks": [f"W{i:02d}" for i in range(weeks)],
                           "forecast": [r.randint(250, 400) for _ in range(weeks)]},
            }
        },
    }  # fmt: skip


def _row(r: random.Random, s: int, c: int, z: int, st: int) -> dict[str, Any]:
    base = r.randint(0, 30)
    challenger = max(0, base + r.randint(-9, 6))
    return {
        "style": f"9942{s:02d}",
        "colour": f"C{c}",
        "size": f"S{z}",
        "store": f"ST{st:03d}",
        "dc": f"DC-0{st % 3 + 1}",
        "base": base,
        "challenger": challenger,
        "delta": challenger - base,
    }


def rows_of(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Every allocation row of ``data``, each with its plan's id (``parent``), in order."""
    found = []
    for pid, plan in data["data"]["iris"]["plans"].items():
        rows = plan["rows"] if "rows" in plan else plan["allocation"]["rows"]
        found += [{"parent": pid, **row} for row in rows]
    return found
