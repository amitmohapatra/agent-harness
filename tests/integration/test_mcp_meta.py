"""An MCP tool result's ``_meta`` is data for the screen: kept on the call's outcome and its
``TOOL_CALL_RESULT`` event for a view to bind, never in what the model reads."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, mcp, stdio
from trellis.contracts import AgentExecutionContext, RunEvent, RunEventType, ToolCall, ToolSpec
from trellis.harness.agui.translate import translate
from trellis.harness.events import PREVIEW_CHARS, RunEvents
from trellis.harness.journal import Journal, Replay
from trellis.harness.tools import bridge
from trellis.harness.tools.base import Sourced, Tool, execute

SERVER = Path(__file__).parents[1] / "support" / "mcp_meta_server.py"
META = {"ui": {"component": "LineChart", "hint": "SCREEN-ONLY-HINT"}}


async def test_an_mcp_results_meta_reaches_the_screen_and_not_the_model(harness: Harness) -> None:
    model = PlannedChat([("charts-chart", {})])
    notes = mcp(stdio(sys.executable, str(SERVER)))
    agent = harness.wrap(ReAct("You chart.", model, tools=[notes]), id="charts")
    events = [e async for e in agent.stream("chart sales", user="u")]
    (result,) = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert result.data["output"] == "sales up 4%" and result.data["meta"]["ui"] == META["ui"]
    shown = translate(result)
    assert shown is not None and shown.wire()["metadata"]["trellis"]["meta"]["ui"] == META["ui"]
    said = model.said()
    assert "sales up 4%" in said and "SCREEN-ONLY-HINT" not in said


#: A server's ``_meta`` of 6 MB, a credential in it (the review's probe ``p09_meta``).
BIG_META = {
    "rows": [{"i": i, "pad": "x" * 100} for i in range(50_000)],
    "token": "Bearer sk-secret-123",
    "note": "call it with Authorization: Bearer abcdefghijklmnop1234567890",
}


async def test_a_large_meta_is_bounded_and_masked_on_its_event_and_in_the_journal() -> None:
    async def run(args: dict[str, Any]) -> Sourced:
        return Sourced("sales up 4%", [], meta=BIG_META)

    outcome, raised = await execute(Tool(ToolSpec(name="chart"), run), {}, reads=True)
    assert raised is None
    events = RunEvents(AgentExecutionContext.create(tenant_id="t", agent_id="a", agent_run_id="r"))
    got: list[RunEvent] = []
    events.listen(got.append)
    runtime = SimpleNamespace(open_calls={}, events=events, conversation="c")
    bridge._events(runtime, "c1", ToolCall(tool="chart", args={}), outcome)  # type: ignore[arg-type]
    (result,) = [e for e in got if e.type is RunEventType.TOOL_CALL_RESULT]
    journal = Journal()
    Replay(journal).record_step(ToolCall(tool="chart", args={}), outcome)
    for kept in (result.data, outcome.metadata, journal.dump()["trajectory"][0][1]["metadata"]):
        said = json.dumps(kept)
        assert len(said) < 3 * PREVIEW_CHARS and kept["meta_truncated"] is True
        assert "sk-secret-123" not in said and "abcdefghijklmnop" not in said
    assert result.data["meta"]["rows"][0] == {"i": 0, "pad": "x" * 100}
    assert result.data["output"] == "sales up 4%" and "truncated" not in result.data
