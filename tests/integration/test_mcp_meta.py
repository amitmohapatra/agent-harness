"""An MCP tool result's ``_meta`` is data for the screen: kept on the call's outcome and its
``TOOL_CALL_RESULT`` event for a view to bind, never in what the model reads."""

from __future__ import annotations

import sys
from pathlib import Path

from tests.support.planned import PlannedChat
from trellis import Harness, ReAct, mcp, stdio
from trellis.contracts import RunEventType
from trellis.harness.agui.translate import translate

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
    assert shown is not None and shown.wire()["meta"]["ui"] == META["ui"]
    said = model.said()
    assert "sales up 4%" in said and "SCREEN-ONLY-HINT" not in said
