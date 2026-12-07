"""Scenario 5 — background work while the user keeps chatting (BG-01, BG-02, BG-10, BG-12).

* Claude: a subagent started in the background (the scripted CLI's ``background`` step); the
  user chats on in the same conversation; the result arrives and a later turn has it; the
  subagent's child run in agent-runs is ``RUNNING`` while it works and ``SUCCESS`` with its
  result after.
* Deep Agents' async sub-agents (``start_async_task`` …) against a stand-in Agent Protocol
  server (``tests/integration/test_react_async_subagent.py``'s), on ``ReAct`` and on
  ``create_deep_agent``: the turn replies at once, the next turn is answered while the task
  runs, a later turn checks it and reads its result.
* Kimi: a command started in the background (``Bash`` with ``run_in_background``) works on past
  the turn that started it, in the process the conversation keeps, and its end reaches a later
  turn: Kimi's notification, naming the file its output is in.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Final, cast

import pytest
from deepagents import create_deep_agent

from tests.integration.test_react_async_subagent import RESULT, StandIn
from tests.scenarios.brains import (
    SYSTEM,
    BrainChat,
    BrainChatModel,
    command,
    parse,
    token,
    wrapped,
)
from tests.scenarios.kit import TOOLS, ClaudeChat, background, history, record
from tests.support.arm import arm
from trellis import Harness, ReAct
from trellis.contracts import RunStatus

pytestmark = [pytest.mark.timeout(600)]
#: what a started background task says its id is (``background``: ``task_`` and 32 hex digits)
TASK_STARTED = re.compile(r"task_id: task_[0-9a-f]{32}")


def plan(*ids: str) -> pytest.MarkDecorator:
    return pytest.mark.plan(*ids)


async def _children(h: Harness, run_id: str) -> list[Any]:
    return [r async for r in h.runs.iterate(parent_run_id=run_id)]


@plan("BG-01", "BG-02", "BG-10")
async def test_claude_background_subagent_while_the_user_chats(
    h: Harness, uid: str, tmp_path: Path
) -> None:
    turns = [
        [background(prompt=f"research {uid}"), {"text": "started it"}],
        [{"text": "ANS {heard}"}],
        [{"text": "ANS {heard}"}],
    ]
    chat = ClaudeChat(h, tmp_path, f"s5c-{uid}", turns)
    agent = chat.agent
    user, thread = f"ada-{uid}", f"chat-{uid}"
    first = await agent.run(
        f"{token(uid, 1)} research it in the background", user=user, thread=thread
    )
    assert first.status is RunStatus.SUCCESS and first.answer == "started it", first.error
    [child] = (await chat.children(first.run_id)).values()
    assert child.status is RunStatus.RUNNING  # working, not done at launch
    second = await agent.run(f"{token(uid, 2)} meanwhile, hello", user=user, thread=thread)
    assert second.status is RunStatus.SUCCESS and token(uid, 2) in second.answer, second.error
    assert (await record(h, child.run_id)).status is RunStatus.RUNNING  # answered while it works
    ended = await chat.finish(child.run_id, f"found {uid}")
    assert ended.status is RunStatus.SUCCESS and f"found {uid}" in str(ended.output), ended
    third = await agent.run(f"{token(uid, 3)} what did it find?", user=user, thread=thread)
    assert third.status is RunStatus.SUCCESS and f"found {uid}" in third.answer, third.answer
    kept = await history(h, user=user, agent_id=agent.id, thread=thread)
    assert sum(token(uid, 3) in c for r, c in kept if r.upper() == "USER") == 1


def _async_spec(server: StandIn) -> dict[str, Any]:
    return {
        "name": "optimizer",
        "description": "Runs the slow optimization, in the background.",
        "graph_id": "optimizer",
        "url": server.url,
    }


@plan("BG-01", "BG-09", "BG-12")
@pytest.mark.parametrize("adapter", ["react", "deepagents"])
async def test_deep_agents_async_task_while_the_user_chats(
    h: Harness, adapter: str, uid: str, tmp_path: Path
) -> None:
    server = StandIn()  # its task works until released
    server.start()
    try:
        if adapter == "react":
            target: Any = ReAct(SYSTEM, BrainChat(), subagents=[_async_spec(server)])
        else:
            target = create_deep_agent(
                model=BrainChatModel(),
                subagents=cast(Any, [_async_spec(server)]),
                system_prompt=SYSTEM,
            )
        agent = arm(h.wrap(target, id=f"s5d-{adapter}-{uid}"), TOOLS)
        user, thread = f"ada-{uid}", f"chat-{uid}"
        start = command(
            "start_async_task", description="Find the optimum.", subagent_type="optimizer"
        )
        first = await agent.run(f"{token(uid, 1)} {start}", user=user, thread=thread)
        assert first.status is RunStatus.SUCCESS, first.error
        [task] = list(server.runs)
        assert task in parse(first.answer).last, first.answer  # the turn replied with the task id
        second = await agent.run(f"{token(uid, 2)} meanwhile, hello", user=user, thread=thread)
        assert second.status is RunStatus.SUCCESS and parse(second.answer).mine == token(uid, 2)
        assert server.status(task) == "running"  # answered while the task works
        server.release()
        check = command("check_async_task", task_id=task)
        third = await agent.run(f"{token(uid, 3)} {check}", user=user, thread=thread)
        assert third.status is RunStatus.SUCCESS, third.error
        assert RESULT in third.answer, third.answer
        assert [c for c in server.calls if c[0] == "POST" and c[1].endswith("/runs")] == [
            ("POST", f"/threads/{task}/runs")
        ], "the task was started more than once"
    finally:
        server.stop()


#: Kimi's notification of a background task that completed, and the file its output is in.
KIMI_TASK_ENDED: Final = re.compile(
    r'<notification[^>]*type="task\.completed".*?<output-file path="([^"]+)"', re.DOTALL
)


@plan("BG-07", "BG-10")
async def test_kimi_background_shell_result_reaches_a_later_turn(
    h: Harness, uid: str, tmp_path: Path
) -> None:
    agent, built = await wrapped(h, "kimi", TOOLS, tmp_path, id=f"s5k-{uid}")
    user, thread = f"ada-{uid}", f"chat-{uid}"
    shell = command(
        "Bash",
        command=f"sleep 8; echo BGDONE-$((40+2))-{uid}",
        run_in_background=True,
        description="a slow job",  # Kimi's Bash asks for one with run_in_background
    )
    first = await agent.run(f"{token(uid, 1)} {shell}", user=user, thread=thread)
    assert first.status is RunStatus.SUCCESS, first.error
    meanwhile = await agent.run(
        f"{token(uid, 2)} meanwhile", user=user, thread=thread
    )  # still working
    assert meanwhile.status is RunStatus.SUCCESS, meanwhile.error
    await asyncio.sleep(10)  # the job ends after the turn that started it ended
    later = await agent.run(f"{token(uid, 3)} is it done?", user=user, thread=thread)
    assert later.status is RunStatus.SUCCESS, later.error
    # Kimi tells its model the job's end in a later turn: that it completed, and the file its
    # output is in (Kimi 2.6.2 and 2.8.1: "Read the output file to retrieve the result")
    ended = KIMI_TASK_ENDED.search(built.model.said())
    assert ended is not None, "the job's end never reached Kimi"
    output = await asyncio.to_thread(Path(ended[1]).read_text)
    assert f"BGDONE-42-{uid}" in output  # it ran to its end


@plan("BG-01")
async def test_react_own_subagent_in_the_background_over_agui(h: Harness, uid: str) -> None:
    import httpx
    from fastapi import FastAPI, Request

    from trellis.harness.agui.sse import decode

    research = h.wrap(ReAct("You research.", BrainChat()), id=f"s5r-research-{uid}")
    chat = h.wrap(ReAct(SYSTEM, BrainChat(), subagents=[research]), id=f"s5r-chat-{uid}")
    app = FastAPI()

    def user_of(request: Request) -> str:
        return f"ada-{uid}"

    chat.serve_chat(app, identity=user_of)
    start = command(
        "start_async_task", description=f"{token(uid, 9)} research", subagent_type=research.id
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agui"
    ) as client:
        sent = await client.post(
            "/agui/run",
            json={
                "threadId": f"t-{uid}",
                "messages": [{"id": "m1", "role": "user", "content": f"{token(uid, 1)} {start}"}],
            },
        )
        events = decode(sent.text)
        assert events[-1][1]["outcome"] == {"type": "success"}, events[-1]
        assert TASK_STARTED.search(json.dumps(events)), "no task was started"


@plan("BG-10", "WF-08")
async def test_claude_workflow_is_one_child_run(h: Harness, uid: str, tmp_path: Path) -> None:
    # a dynamic workflow's Workflow call, as the bundled CLI makes it: a script, its agents its
    # own (the scripted CLI's shape since a workflow became one child run)
    script = "export const meta = { name: 'probe', description: 'probe', phases: [] }\nreturn 1"
    claude = [{"workflow": {"id": "w1", "name": "probe", "script": script}}]
    agent, _ = await wrapped(h, "claude_agent_sdk", TOOLS, tmp_path, id=f"s5w-{uid}", claude=claude)
    done = await agent.run(
        f"{token(uid, 1)} run the workflow", user=f"ada-{uid}", thread=f"t-{uid}"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    children = await _children(h, done.run_id)
    assert len(children) == 1, children  # one run for the workflow
