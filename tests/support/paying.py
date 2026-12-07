"""A conversation that pays when asked, on the frameworks that keep a session of their own
(``Adapter.sessions``): Claude Code (the stand-in CLI, ``fake_claude_cli``) and Kimi Code
(``kimi acp``, its model a planned endpoint). "pay 11" calls ``pay`` — a write, so a person is
asked first — and, told the person approved the call (its resume), calls it again; any other
message is answered."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Final

from tests.support.adapters import BUILDERS
from tests.support.arm import arm
from tests.support.kimi import result_text, text_of, unreminded
from trellis import Harness, tool
from trellis.contracts import RunStatus
from trellis.harness.bridges.resumed import RESUMED_CALL

#: the frameworks that keep a session of their own
SESSIONED: Final = ("claude_agent_sdk", "kimi")
THREAD: Final = "t1"
PAY: Final = "pay 11"
#: the start of what a resumed session is told of the call a person approved
APPROVED: Final = RESUMED_CALL.split("{", 1)[0]
#: what ``pay`` paid, in order (a test clears it)
PAID: list[int] = []


@tool(side_effects="write")
def pay(amount: int) -> str:
    """Pay an amount (amount: whole units, such as 5)."""
    PAID.append(amount)
    return f"paid {amount}"


async def payer(framework: str, h: Harness, tmp: Path, **wrapped: Any) -> tuple[Any, Any]:
    """The agent — memory off, unless ``wrapped`` (``Harness.wrap``'s) says otherwise — and what
    its model is sent: Claude Code's record (the stand-in's), Kimi's endpoint."""
    seen: list[Any] = []
    target, tools = await BUILDERS[framework](h, [pay], tmp, [], seen=seen)
    sent = seen[-1]
    if framework == "kimi":
        sent.turns = _kimi_turn
    else:
        keyed = tmp / "keyed.json"
        paying = [{"tool": "pay", "args": {"amount": 11}}, {"text": "Paid."}]
        keyed.write_text(json.dumps([[PAY, paying]]))
        target = dataclasses.replace(target, env={**target.env, "FAKE_CLAUDE_KEYED": str(keyed)})
    wrapped = {"without": {"memory"}, **wrapped}
    return arm(h.wrap(target, id=f"payer-{framework}", **wrapped), tools), sent


def _kimi_turn(body: dict[str, Any]) -> Any:
    """Kimi's model: the latest prompt "pay 11", or the resume after it, pays (once: no result
    after it yet); any other answers."""
    messages = body["messages"]
    last = max(i for i, m in enumerate(messages) if m["role"] == "user")
    said = unreminded(text_of(messages[last].get("content")))
    ran = [result_text(m.get("content")) for m in messages[last + 1 :] if m["role"] == "tool"]
    if (said.endswith(PAY) or APPROVED in said) and not ran:
        return ("mcp__trellis__pay", {"amount": 11})
    return "Paid." if ran else "Done."


async def paused_and_answered(agent: Any) -> None:
    """A turn, then one paused on a write, a new message while it waits, the answer that
    resumes it (the payment made), and two turns after."""
    first = await agent.run("hello", user="ada", thread=THREAD)
    assert first.status is RunStatus.SUCCESS, first.error
    paused = await agent.run(PAY, user="ada", thread=THREAD)
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    asked = await agent.run("is it paid?", user="ada", thread=THREAD)
    assert asked.status is RunStatus.SUCCESS and PAID == [], asked.error
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS and PAID == [11], done.error
    for said in ("thanks", "bye"):
        later = await agent.run(said, user="ada", thread=THREAD)
        assert later.status is RunStatus.SUCCESS, later.error
