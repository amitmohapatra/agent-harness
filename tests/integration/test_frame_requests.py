"""What every adapter sends its model beside the team's own instructions, the tool definitions
and the conversation's history, in each memory mode: push (``recall`` on: what memory ranks is
printed) and search (``without=["recall"]``: the model searches). One turn, a scripted memory
service, a scripted model, the day said as ``<day>``: the captures are deterministic and
committed (``golden/frame/``), so a change to what a model is sent is a reviewed diff of them.
``TRELLIS_WRITE_GOLDEN=1`` writes them instead of comparing."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Final

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from tests.support.adapters import BUILDERS, SYSTEM
from tests.support.arm import declaring
from tests.support.memory import FakeMemoryService
from tests.support.planned import PlannedChat, PlannedChatModel, PlannedModel
from trellis import Harness, Runtime
from trellis.harness.tools.convert import text_of

GOLDEN: Final = Path(__file__).parent / "golden" / "frame"
WRITE: Final = os.environ.get("TRELLIS_WRITE_GOLDEN") == "1"
QUESTION: Final = "Which file format do I like for reports?"
#: The memory service's prompt form for the question, as it renders a push context: the user's
#: profile, the legend, the ranked memories and their status. A search context (``recall:
#: false``) is the same build without what was ranked (``FakeMemoryService.ranked_out``).
RENDERED: Final = (
    "## Profile\n### user\nname: Ada\n### rules\n- Reports as CSV (said 2026-10-15)\n\n"
    "## How to read memory\n- [m1] a memory: something said or learned: cite it by that id, "
    "which the memory tools take.\n- A memory line: the day it was said (year-month-day, "
    "weekday), who said it (their id; assistant for an agent's reply), what was said.\n\n"
    "## Memories\n- [m1] 2026-10-15 (Thu), ada: Send me reports as CSV, never PDF.\n\n"
    "## Evidence status (long-term memory)\nINCOMPLETE"
)
MODES: Final = {"push": (), "search": ("recall",)}
#: A day as the harness says it (``snapshots.said``): the captures hold ``<day>``.
DAY: Final = re.compile(r"\w{3} \d{4}-\d{2}-\d{2}(, \d\d:00-\d\d:59)?")
LIBRARY_ADAPTERS: Final = [
    "function",
    "react",
    "langgraph",
    "middleware",
    "graph",
    "deepagents",
    "openai_agents",
]


def _text(content: Any) -> str:
    return text_of(content) if not isinstance(content, str) else content


def _messages(model: Any) -> tuple[str, str]:
    """The first request's instructions and its last user message, by the model's kind."""
    if isinstance(model, PlannedChat):
        sent = model.requests[0]["messages"]
        system = "\n\n".join(_text(m["content"]) for m in sent if m["role"] == "system")
        user = [_text(m["content"]) for m in sent if m["role"] == "user"][-1]
        return system, user
    if isinstance(model, PlannedChatModel):
        sent: list[BaseMessage] = model.seen[0]
        system = "\n\n".join(m.text for m in sent if isinstance(m, SystemMessage))
        user = [m.text for m in sent if isinstance(m, HumanMessage)][-1]
        return system, user
    if isinstance(model, PlannedModel):
        items = [i for i in model.inputs[0] if isinstance(i, dict) and i.get("role") == "user"]
        return model.system or "", _text(items[-1]["content"])
    sent = model.requests[0]["messages"]  # Kimi's endpoint: Kimi's own instructions are Kimi's
    return "", [_text(m["content"]) for m in sent if m["role"] == "user"][-1]


def captured(system: str, turn: str) -> str:
    """What the model was sent beside the team's prompt (``SYSTEM``) and the question, the day
    as ``<day>``."""
    extra = system.replace(SYSTEM, "<team prompt>", 1) if system else ""
    before = turn.replace(QUESTION, "<question>")
    return DAY.sub("<day>", f"== instructions\n{extra}\n== turn\n{before}\n")


def compared(name: str, text: str) -> None:
    path = GOLDEN / f"{name}.txt"
    if WRITE:
        GOLDEN.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return
    assert path.read_text() == text, f"{name}: the request changed (TRELLIS_WRITE_GOLDEN=1)"


def _service() -> FakeMemoryService:
    return FakeMemoryService(context_text=RENDERED, evidence_status="INCOMPLETE", shown=["mem_1"])


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("framework", LIBRARY_ADAPTERS)
async def test_what_each_adapter_sends_beside_the_team_prompt(
    tmp_path: Path, framework: str, mode: str
) -> None:
    service = _service()
    seen: list[Any] = []
    async with Harness(memory=service.client()) as h:
        target, tools = await BUILDERS[framework](h, [], tmp_path, [], seen=seen)
        if framework == "function":

            async def told(input: Any, agent: Runtime) -> str:
                return str(agent.context)

            target = told
        agent = h.wrap(target, tools=tools, id=f"frame-{framework}", without=list(MODES[mode]))
        result = await agent.run(QUESTION, user="ada", thread="t1")
    assert result.error is None, result.error
    if framework == "function":
        compared(f"{framework}-{mode}", captured("", f"{result.answer}\n\n{QUESTION}"))
        return
    compared(f"{framework}-{mode}", captured(*_messages(seen[0])))


@pytest.mark.host_execution
@pytest.mark.parametrize("mode", list(MODES))
async def test_what_claude_is_sent_beside_the_team_prompt(tmp_path: Path, mode: str) -> None:
    service = _service()
    seen: list[Any] = []
    async with Harness(memory=service.client()) as h:
        options, _ = await BUILDERS["claude_agent_sdk"](h, [], tmp_path, [], seen=seen)
        agent = h.wrap(options, id="frame-claude", without=list(MODES[mode]))
        result = await agent.run(QUESTION, user="ada", thread="t1")
    assert result.error is None, result.error
    record = json.loads(await asyncio.to_thread(Path(seen[0]).read_text))
    compared(
        f"claude_agent_sdk-{mode}",
        captured(record["system_prompt"] or "", f"{record['context']}\n\n{QUESTION}"),
    )


@pytest.mark.parametrize("mode", list(MODES))
async def test_what_kimi_is_sent_beside_its_own_prompt(tmp_path: Path, mode: str) -> None:
    service = _service()
    seen: list[Any] = []
    async with Harness(memory=service.client()) as h:
        target, _ = await BUILDERS["kimi"](h, [], tmp_path, [], seen=seen)
        agent = h.wrap(target, id="frame-kimi", without=list(MODES[mode]))
        result = await agent.run(QUESTION, user="ada", thread="t1")
    assert result.error is None, result.error
    compared(f"kimi-{mode}", captured(*_messages(seen[0])))


@pytest.mark.host_execution
@pytest.mark.parametrize("mode", list(MODES))
async def test_what_an_openai_sandbox_agent_is_sent(tmp_path: Path, mode: str) -> None:
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    service = _service()
    model = PlannedModel([])
    target = SandboxAgent(name="box", instructions=SYSTEM, model=model, capabilities=[Shell()])
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    async with Harness(memory=service.client()) as h:
        agent = declaring(h).wrap(
            target,
            id="frame-sandbox",
            without=list(MODES[mode]),
            framework_options={"run_config": config},
        )
        result = await agent.run(QUESTION, user="ada", thread="t1")
    assert result.error is None, result.error
    system, turn = _messages(model)
    # the SDK's own sandbox prompt and its capabilities' instructions follow the team's prompt
    compared(f"sandbox_agent-{mode}", captured(system.split("\n\n# ", 1)[0], turn))
