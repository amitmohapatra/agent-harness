"""What the tests of views and data references share: two stored results stood in for
(``tests/support/shown.py``), a chat run's AG-UI events, and the views it sent."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI

from trellis.harness.agui.sse import decode

PATH = "/chat"
ORDERS = [{"id": n, "region": "EU" if n % 2 else "US", "total": n * 10} for n in range(120)]
REGIONS = [{"region": "EU", "total": 3600}, {"region": "US", "total": 3540}]
RESULTS = {"r1": {"orders": ORDERS}, "r2": {"regions": REGIONS}}
ROW_MARK = "2990"  # a value of a row past the first page: never in what the model reads


async def chat(agent: Any, text: str = "show my orders") -> list[dict[str, Any]]:
    """The AG-UI events of one chat run of ``agent``."""
    app = FastAPI()
    agent.serve_chat(app, path=PATH, identity=lambda request: "u1")
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": text}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        response = await c.post(f"{PATH}/run", json=body)
    return [event for _, event in decode(response.text)]


def activities(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("activityType") == "trellis.view"]


def rendered(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["content"] for e in activities(events)]


def result_of(events: list[dict[str, Any]]) -> str:
    (said,) = [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    return str(said)
