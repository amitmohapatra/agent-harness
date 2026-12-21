"""`suite: stack`'s end-to-end smoke, after the health checks: one of everything the suites
lean on, the cheapest way it can be done for real (``source suite.env`` first).

1. agent-runs: a run created, finished, and read back from the real service (its database);
2. the memory service: a memory written for a user and recalled by meaning (the local
   embedding model ranks it; no model call: a tenant with no model registered is recall-only);
3. the gateway (when ``LLM_GATEWAY=bifrost``): its MCP clients list the fixture's tools, the
   default virtual key lists models, a call with no key is refused, and ONE chat completion of
   at most 16 tokens from ``claude-haiku-5-5`` through Bifrost and the spend meter (about
   $0.00002), whose ledger must then show it.

Prints one line per check; exits 1 when one fails.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import httpx

from trellis.memory import MemoryClient

failed = 0


def line(ok: bool, what: str, detail: str = "") -> None:
    global failed
    failed += not ok
    sys.stdout.write(f"  {'ok  ' if ok else 'FAIL'} {what}{(': ' + detail) if detail else ''}\n")
    sys.stdout.flush()


async def runs() -> None:
    url, key = os.environ["RUNS_URL"], os.environ["TRELLIS_API_KEY"]
    agent = f"smoke-{uuid.uuid4().hex[:6]}"
    async with httpx.AsyncClient(base_url=url, headers={"X-API-Key": key}, timeout=30) as c:
        made = await c.post("/v1/runs", json={"tenant_id": os.environ["SVC_TENANT"], "agent_id": agent,
                                                "input": {"q": "smoke"}})
        if made.status_code != 201:
            return line(False, "agent-runs: create a run", f"{made.status_code} {made.text[:300]}")
        run = made.json()
        done = await c.post(f"/v1/runs/{run['run_id']}/finish",
                            json={"status": "SUCCESS", "output": "smoked", "error": None})
        back = await c.get(f"/v1/runs/{run['run_id']}")
        ok = done.status_code < 300 and back.status_code == 200 and back.json().get("status") == "SUCCESS"
        line(ok, "agent-runs: a run created, finished and read back",
             f"run {run['run_id']} tenant {run.get('tenant_id')} status {back.json().get('status')}"
             if back.status_code == 200 else f"{done.status_code}/{back.status_code} {back.text[:300]}")


async def memory() -> None:
    url, key = os.environ["MEMORY_URL"], os.environ["TRELLIS_API_KEY"]
    user = f"smoke-{uuid.uuid4().hex[:6]}"
    async with MemoryClient(url, api_key=key, timeout=60) as client:
        ctx = client.bind(user_id=user, agent_id="smoke")
        await ctx.remember("The smoke test's favourite colour is ultramarine blue.",
                           idempotency_key=f"smoke-{user}")
        found, deadline = "", time.monotonic() + 90
        while time.monotonic() < deadline:
            items = await ctx.search("what colour does the smoke test like?", limit=5)
            found = json.dumps([i.model_dump(mode="json") for i in items])
            if "ultramarine" in found:
                break
            await asyncio.sleep(2)
        line("ultramarine" in found, "memory: a memory written and recalled by meaning",
             f"user {user}" if "ultramarine" in found else f"recall answered {found[:300]}")


async def gateway() -> None:
    base = os.environ["LLM_BASE_URL"]
    origin, vk = base.removesuffix("/v1"), os.environ["LLM_API_KEY"]
    async with httpx.AsyncClient(timeout=60) as c:
        clients = (await c.get(f"{origin}/api/mcp/clients")).json()
        items = clients.get("clients", clients) if isinstance(clients, dict) else clients
        named = {(i.get("config") or i).get("name"): len(i.get("tools") or []) for i in items}
        want = {"trellislivewiki", "trellislivewiki2", "trellislivewiki3", "trellisliveops"}
        line(want <= set(named) and all(named[n] for n in want),
             "gateway: the four fixture MCP clients are connected with tools", str(named))
        models = await c.get(f"{base}/models", headers={"authorization": f"Bearer {vk}"})
        line(models.status_code == 200, "gateway: the default virtual key lists models",
             f"{models.status_code} {models.text[:200] if models.status_code != 200 else ''}")
        none = await c.post(f"{base}/chat/completions", json={
            "model": "anthropic/claude-haiku-5-5", "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}]})
        line(none.status_code in (401, 403), "gateway: a model call with no key is refused",
             str(none.status_code))
        said = await c.post(f"{base}/chat/completions", headers={"authorization": f"Bearer {vk}"},
                            json={"model": "anthropic/claude-haiku-5-5", "max_tokens": 16,
                                  "messages": [{"role": "user", "content": "Reply with the one word: ready"}]})
        text = ""
        if said.status_code == 200:
            text = (said.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""
        line(said.status_code == 200, "gateway: one claude-haiku-5-5 call through Bifrost",
             f"{said.status_code} {text[:60]!r}" if said.status_code == 200 else f"{said.status_code} {said.text[:400]}")
    ledger = Path(os.environ["SVC_HOME"]) / "meter.jsonl"
    rows = [json.loads(r) for r in ledger.read_text().splitlines()] if ledger.is_file() else []
    paid = [r for r in rows if r.get("path", "").endswith("/messages") and not r.get("refused")]
    line(bool(paid), "meter: the call went through the spend meter",
         f"{len(paid)} call(s), ${sum(r.get('usd', 0) for r in rows):.6f}" if paid
         else "the ledger has no /v1/messages call: Bifrost does not reach Anthropic through the meter")


async def main() -> int:
    await runs()
    await memory()
    if os.environ.get("LLM_GATEWAY") == "bifrost" and os.environ.get("SVC_NO_GATEWAY") != "1":
        await gateway()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
