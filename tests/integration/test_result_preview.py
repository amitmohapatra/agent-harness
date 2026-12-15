"""A tool result's preview on the stream: a structured result over the limit is valid JSON cut
at element boundaries, marked ``truncated``, and carries the outcome's artifacts — on AG-UI and
on A2A alike."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from trellis.contracts import (
    AgentExecutionContext,
    ArtifactRef,
    RunEvent,
    RunEventType,
    ToolCall,
    ToolOutcome,
)
from trellis.harness.a2a.translate import update_for, values
from trellis.harness.agui.translate import translate
from trellis.harness.events import PREVIEW_CHARS, RunEvents, preview
from trellis.harness.tools import bridge


def _context() -> AgentExecutionContext:
    return AgentExecutionContext.create(tenant_id="t", agent_id="a", agent_run_id="run_1")


def _result(output: Any, **data: Any) -> RunEvent:
    events = RunEvents(_context())
    got: list[RunEvent] = []
    events.listen(got.append)
    events.tool(RunEventType.TOOL_CALL_RESULT, "c1", output=output, **data)
    return got[0]


def _agui(event: RunEvent) -> dict[str, Any]:
    found = translate(event)
    assert found is not None
    return found.wire()


def _a2a(event: RunEvent) -> dict[str, Any]:
    update = update_for(event)
    assert update is not None
    (value,) = values(update.parts)
    return value


BIG = {"name": "plan", "rows": [{"id": n, "note": "x" * 40} for n in range(500)], "tail": 1}


def test_a_big_dict_previews_as_cut_json_marked_truncated_on_both_transports() -> None:
    event = _result(BIG)
    assert event.data["truncated"] is True
    cut = event.data["output"]
    assert cut["name"] == "plan" and 0 < len(cut["rows"]) < 500 and "tail" not in cut
    assert cut["rows"][0] == {"id": 0, "note": "x" * 40}
    assert len(json.dumps(cut)) <= PREVIEW_CHARS
    shown = _agui(event)
    assert json.loads(shown["content"]) == cut and shown["truncated"] is True
    sent = _a2a(event)
    assert sent["output"] == cut and sent["truncated"] is True


def test_a_big_list_keeps_its_leading_items_whole() -> None:
    items = [{"id": n, "v": "y" * 30} for n in range(400)]
    cut = preview(items)
    assert isinstance(cut, list) and 0 < len(cut) < 400
    assert cut == items[: len(cut)] or cut[:-1] == items[: len(cut) - 1]
    assert len(json.dumps(cut)) <= PREVIEW_CHARS
    assert json.loads(_agui(_result(items))["content"]) == cut


def test_one_huge_string_inside_is_cut_not_dropped() -> None:
    cut = preview({"text": "z" * 10_000})
    assert cut["text"].startswith("zzz") and cut["text"].endswith("…")
    assert len(json.dumps(cut)) <= PREVIEW_CHARS


def test_a_big_string_stays_a_cut_string_marked_truncated() -> None:
    event = _result("s" * 5000)
    assert event.data == {"output": "s" * PREVIEW_CHARS + "…", "truncated": True}
    assert _agui(event)["truncated"] is True and _a2a(event)["truncated"] is True


def test_a_small_result_is_unchanged_and_not_marked() -> None:
    event = _result({"ok": 1})
    assert event.data == {"output": {"ok": 1}}
    shown = _agui(event)
    assert shown["content"] == '{"ok": 1}' and "truncated" not in shown
    assert "truncated" not in _a2a(event)


def test_a_results_artifacts_ride_on_its_result_event_on_both_transports() -> None:
    events = RunEvents(_context())
    got: list[RunEvent] = []
    events.listen(got.append)
    runtime = SimpleNamespace(open_calls={}, events=events, conversation="conv")
    ref = ArtifactRef(artifact_id="art_1", type="json", metadata={"outline": {"ref": "r1"}})
    outcome = ToolOutcome(tool="t", output=BIG, artifacts=[ref])
    bridge._events(runtime, "c1", ToolCall(tool="t", args={}), outcome)  # type: ignore[arg-type]
    (result,) = [e for e in got if e.type is RunEventType.TOOL_CALL_RESULT]
    dumped = [ref.model_dump(mode="json", exclude_none=True)]
    assert result.data["artifacts"] == dumped and result.data["truncated"] is True
    assert _agui(result)["artifacts"] == dumped
    assert _a2a(result)["artifacts"] == dumped
    plain = ToolOutcome(tool="t", output="ok")
    bridge._events(runtime, "c2", ToolCall(tool="t", args={}), plain)  # type: ignore[arg-type]
    assert "artifacts" not in got[-1].data


def test_a_dict_that_is_not_json_previews_as_its_text() -> None:
    odd = {(1, 2): "x" * 3000}
    assert preview(odd) == repr(odd)[:PREVIEW_CHARS] + "…"
    small = {(1, 2): "x"}
    assert preview(small) is small  # as it was before
