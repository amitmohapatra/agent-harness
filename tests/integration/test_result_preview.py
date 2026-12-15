"""A tool result's preview on the stream: a structured result over the limit is valid JSON cut
at element boundaries, marked ``truncated``, and carries the outcome's artifacts — on AG-UI and
on A2A alike."""

from __future__ import annotations

import datetime
import decimal
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from trellis.contracts import (
    AgentExecutionContext,
    ArtifactRef,
    RunEvent,
    RunEventType,
    ToolCall,
    ToolOutcome,
)
from trellis.harness import trail
from trellis.harness.a2a.translate import update_for, values
from trellis.harness.agui.translate import translate
from trellis.harness.events import PREVIEW_CHARS, RunEvents, preview
from trellis.harness.journal import Journal, Replay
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


def _beside(shown: dict[str, Any]) -> dict[str, Any]:
    """What an AG-UI ``TOOL_CALL_RESULT`` carries beside its content: in its ``metadata``."""
    return shown["metadata"]["trellis"]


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
    assert json.loads(shown["content"]) == cut and _beside(shown)["truncated"] is True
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


@pytest.mark.parametrize(
    "text", ["row,1\n" * 2_000, "é\t" * 4_000, '"q"' * 3_000], ids=["lines", "accents", "quotes"]
)
def test_a_string_inside_that_json_escapes_is_cut_to_fit_not_dropped(text: str) -> None:
    """A command's output (lines), accents, quotes: each character more than one of JSON."""
    cut = preview({"exit_code": 0, "stdout": text})
    assert cut["exit_code"] == 0 and text.startswith(cut["stdout"][:-1]), cut
    assert cut["stdout"].endswith("…") and len(cut["stdout"]) > 100
    assert len(json.dumps(cut)) <= PREVIEW_CHARS


def test_a_big_string_stays_a_cut_string_marked_truncated() -> None:
    event = _result("s" * 5000)
    assert event.data == {"output": "s" * PREVIEW_CHARS + "…", "truncated": True}
    assert _beside(_agui(event))["truncated"] is True and _a2a(event)["truncated"] is True


def test_a_small_result_is_unchanged_and_not_marked() -> None:
    event = _result({"ok": 1})
    assert event.data == {"output": {"ok": 1}}
    shown = _agui(event)
    assert shown["content"] == '{"ok": 1}' and "metadata" not in shown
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
    assert _beside(_agui(result))["artifacts"] == dumped
    assert _a2a(result)["artifacts"] == dumped
    plain = ToolOutcome(tool="t", output="ok")
    bridge._events(runtime, "c2", ToolCall(tool="t", args={}), plain)  # type: ignore[arg-type]
    assert "artifacts" not in got[-1].data


#: Results a function tool returns (pandas ``to_dict``, an ORM's rows) holding values JSON has
#: no place for: over the limit, and short.
UNPLAIN = {
    "datetime_big": [datetime.datetime(2024, 1, 1)] * 300,
    "decimal_big": [decimal.Decimal("1.1")] * 1000,
    "uuid_big": [uuid.UUID(int=1)] * 100,
    "bytes_big": [b"\x00\xff" * 10] * 300,
    "nan_big": [float("nan")] * 2000,
    "inf_big": [float("inf"), float("-inf")] * 600,
    "set_big": {"s": set(range(1000))},
    "small_datetime": [datetime.datetime(2024, 1, 1)],
    "small_nan": {"a": float("nan")},
    "tuple_key": {(1, 2): "x" * 3000},
}


def _strict(text: str) -> Any:
    def refuse(constant: str) -> Any:
        raise ValueError(constant)

    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize("output", UNPLAIN.values(), ids=list(UNPLAIN))
def test_a_preview_is_plain_json_on_both_transports_whatever_the_result_holds(
    output: Any,
) -> None:
    event = _result(output)
    shown = event.data["output"]
    assert _strict(json.dumps(shown, allow_nan=False)) == shown
    assert _strict(_agui(event)["content"]) == shown
    assert _a2a(event)["output"] == shown  # a data part, never the text of a Python repr


def test_a_value_json_has_no_place_for_is_written_as_its_text_as_everywhere() -> None:
    when = datetime.datetime(2024, 1, 1)
    assert preview([when, decimal.Decimal("1.10"), b"\xff", float("nan")]) == [
        str(when),
        "1.10",
        str(b"\xff"),
        "nan",
    ]
    assert preview({(1, 2): "x", 1: "y", None: "z"}) == {"(1, 2)": "x", "1": "y", "null": "z"}
    assert [preview(v) for v in (None, 3, 1.5, float("inf"))] == [None, 3, 1.5, "inf"]


def test_a_result_that_was_plain_json_is_the_same_object_and_not_marked() -> None:
    small = {"ok": [1, 2.5, None, "x"], "1": True}
    event = _result(small)
    assert event.data["output"] is small and "truncated" not in event.data
    assert _result([datetime.datetime(2024, 1, 1)]).data.keys() == {"output"}


def test_a_first_value_that_cannot_be_cut_leaves_the_text_of_its_json_cut() -> None:
    cut = preview({"n": 10**3000, "b": "x" * 3000})
    assert isinstance(cut, str) and cut.startswith('{"n": 1000') and cut.endswith("…")
    assert len(cut) == PREVIEW_CHARS + 1


@pytest.mark.parametrize("output", [UNPLAIN["bytes_big"], UNPLAIN["nan_big"]], ids=["bytes", "nan"])
def test_the_journal_saves_and_reads_back_a_cut_preview_of_any_result(output: Any) -> None:
    journal = Journal()
    Replay(journal).record_step(ToolCall(tool="t", args={}), ToolOutcome(tool="t", output=output))
    text = json.dumps(journal.dump(), allow_nan=False)
    ((_, kept),) = Journal.model_validate(_strict(text)).trajectory
    assert kept.metadata == {"truncated": True}


def test_the_runs_record_marks_a_cut_structured_result_preview_only_after_a_restart() -> None:
    journal = Journal()
    replay = Replay(journal)
    replay.record_step(ToolCall(tool="t", args={}), ToolOutcome(tool="t", output=BIG))
    replay.record_step(ToolCall(tool="t", args={}), ToolOutcome(tool="t", output={"ok": 1}))
    here = json.loads(trail.record_of(journal, {}, {}, run_id="r"))
    assert [s.get("preview_only") for s in here["steps"]] == [None, None]  # whole in process
    restarted = Journal.model_validate(json.loads(json.dumps(journal.dump())))
    steps = json.loads(trail.record_of(restarted, {}, {}, run_id="r"))["steps"]
    assert [s.get("preview_only") for s in steps] == [True, None]


#: The AG-UI 1.0 schema of ``TOOL_CALL_RESULT`` (copied from the spec with its licence).
TOOL_CALL_RESULT_SCHEMA = (
    Path(__file__).parents[1] / "support" / "agui_1_0_tool_call_result.schema.json"
)
#: Members main already put on every event, which the 1.0 schema does not declare here.
ON_EVERY_EVENT = ("threadId", "runId")


@pytest.mark.parametrize(
    "data",
    [
        {"output": {"ok": 1}},
        {"output": BIG, "meta": {"ui": "x"}},
        {"output": "s" * 5000, "status": "ok", "tool": "t"},
    ],
    ids=["small", "cut-with-meta", "cut-text"],
)
def test_a_tool_call_result_is_valid_ag_ui_1_0(data: dict[str, Any]) -> None:
    validator = Draft202012Validator(json.loads(TOOL_CALL_RESULT_SCHEMA.read_text()))
    shown = _agui(_result(**data))
    errors = [
        e.message
        for e in validator.iter_errors({k: v for k, v in shown.items() if k not in ON_EVERY_EVENT})
    ]
    assert errors == []
