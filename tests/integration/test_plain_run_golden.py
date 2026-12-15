"""Regression pin against ``main``: a run that uses none of the large-result or screen features
(one small tool result, no front end) sends the model, and streams to its caller, exactly what
it did on ``main`` before them, on each adapter. Each adapter's requests and event stream are
compared with a snapshot taken on ``main`` (``golden/plain_<adapter>.json``), without what
changes from run to run (ids, times, the day the instructions say); a change that must change
them updates the snapshot on purpose (``TRELLIS_GOLDEN_UPDATE=1``), as
``test_react_golden.py`` does."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm
from tests.support.planned import PlannedChatModel, PlannedModel
from trellis import Harness, tool

GOLDEN: Final = Path(__file__).parent / "golden"
#: the adapters pinned: those whose test model records the requests it was sent, and Claude
#: Code's scripted CLI (its stream only: its requests are the CLI's own)
PINNED: Final = (
    "react",
    "react-deep",
    "langgraph",
    "middleware",
    "graph",
    "deepagents",
    "openai_agents",
    "claude_agent_sdk",
)
#: what changes from run to run: ids, times, temporary paths, the day the instructions say
VARYING: Final = [
    (re.compile(r"It is now [^(]*\("), "It is now <day> ("),
    (re.compile(r"\b(run|call|msg|resp|fc|tool|toolu|span|trace|att|thread|item)_[0-9A-Za-z_-]{6,}"),
     r"\1_<id>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<uuid>"),
    (re.compile(r"\b[0-9a-f]{24,64}\b"), "<hex>"),
    (re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)?"), "<time>"),
    (re.compile(r"/tmp/[^\"\s]*"), "<tmp>"),
]  # fmt: skip
#: event data members that are a clock reading or a measure of time
TIMED: Final = re.compile(r"(timestamp|_at|_ms|seconds|duration|elapsed|latency)$")


@tool(side_effects="read")
def stock(sku: str) -> str:
    """Units of a SKU in stock now.

    Args:
        sku: The SKU, such as SKU-1.
    """
    return f"{sku}: 3 left"


def steady(value: Any) -> Any:
    """``value`` without what changes from run to run."""
    if isinstance(value, dict):
        return {k: "<timed>" if TIMED.search(k) else steady(v) for k, v in value.items()}
    if isinstance(value, list):
        return [steady(v) for v in value]
    if isinstance(value, str):
        for pattern, said in VARYING:
            value = pattern.sub(said, value)
    return value


def requests_of(model: Any) -> Any:
    """What the model was sent, as its test model records it: a chat endpoint's bodies; a
    LangChain model's messages, tools and options; an OpenAI Agents model's system prompt,
    input, tools and their descriptions. None for Claude Code: its requests are the CLI's."""
    if isinstance(model, PlannedChatModel):
        messages = [[m.model_dump() for m in call] for call in model.seen]
        sent: Any = {"messages": messages, "options": model.requests}
    elif isinstance(model, PlannedModel):
        sent = {"system": model.system, "input": model.inputs, "described": model.described}
    else:
        sent = getattr(model, "requests", None)
    return json.loads(json.dumps(sent, default=str)) if sent else []


@pytest.mark.parametrize("adapter", PINNED)
async def test_a_plain_run_sends_and_streams_what_it_did_on_main(
    harness: Harness, tmp_path: Path, adapter: str
) -> None:
    seen: list[Any] = []
    target, tools = await ARMS[adapter](harness, [stock], tmp_path, [("stock", {"sku": "SKU-1"})],
                                        seen=seen)  # fmt: skip
    agent = arm(harness.wrap(target, id="plain", framework_options=options_of(target)), tools)
    events = [e async for e in agent.stream("how many SKU-1?", user="ada")]
    assert events[-1].data.get("status") in (None, "success", "SUCCESS"), events[-1]
    got = steady(
        {
            "requests": requests_of(seen[0]),
            "events": [{"type": e.type.value, "data": json.loads(json.dumps(e.data, default=str))}
                       for e in events],
        }
    )  # fmt: skip
    golden = GOLDEN / f"plain_{adapter.replace('-', '_')}.json"
    if os.environ.get("TRELLIS_GOLDEN_UPDATE"):
        golden.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n")
    want = json.loads(golden.read_text())
    assert got["requests"] == want["requests"]
    assert got["events"] == want["events"]
