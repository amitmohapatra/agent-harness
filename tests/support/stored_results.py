"""What the tests of data references and the calls route share: two stored results stood in
for (``tests/support/shown.py``), and a chat run's AG-UI events."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI

from trellis.harness.agui.sse import decode

PATH = "/chat"
ORDERS = [{"id": n, "region": "EU" if n % 2 else "US", "total": n * 10} for n in range(120)]
REGIONS = [{"region": "EU", "total": 3600}, {"region": "US", "total": 3540}]
RESULTS = {"r1": {"orders": ORDERS}, "r2": {"regions": REGIONS}}


async def chat(agent: Any, text: str = "show my orders") -> list[dict[str, Any]]:
    """The AG-UI events of one chat run of ``agent``."""
    app = FastAPI()
    agent.serve_chat(app, path=PATH, identity=lambda request: "u1")
    body = {"threadId": "t1", "messages": [{"id": "m1", "role": "user", "content": text}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://a") as c:
        response = await c.post(f"{PATH}/run", json=body)
    return [event for _, event in decode(response.text)]


def result_of(events: list[dict[str, Any]]) -> str:
    (said,) = [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    return str(said)
