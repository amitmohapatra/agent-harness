"""A reader's call (``query_result``, ``read_file``) that raises an error nobody expected fails
that call, as any tool's call that raises does (``tools.base.execute``, the one shared decision
point): the model reads a typed error, the stream ends the call failed with the error's class,
the run's steps record it failed — and the run goes on to its answer, on every arm. Never the
run ending on it (H41's ``_csv.Error`` ended turns as ``RUN_ERROR``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import pytest

from tests.support.adapters import ARMS, options_of
from tests.support.arm import arm
from tests.support.planned import Reworded
from trellis import Harness, Hooks, Settings, tool
from trellis.contracts import RunEventType, ToolCall, ToolOutcome, ToolStatus
from trellis.harness.journal import content_key
from trellis.harness.tools import query, results
from trellis.harness.tools.convert import text_of

PAD: Final = "x" * 1800


REGIONS: Final = {"regions": [{"region": f"R{n:02d}", "detail": PAD} for n in range(50)]}


@tool(side_effects="read")
def list_regions() -> dict[str, Any]:
    """Every region, with its detail."""
    return REGIONS


class Unexpected(RuntimeError):
    """An error no reader expects."""


class Seen(Hooks):
    """What the run's hooks are told: each call's outcome, and each error."""

    def __init__(self) -> None:
        self.outcomes: list[ToolOutcome] = []
        self.errors: list[Exception] = []

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
        self.outcomes.append(outcome)
        return outcome

    async def on_error(self, stage: Any, error: Exception) -> None:
        self.errors.append(error)


#: the regions' kept path, by their content: a CLI's script is fixed when it is built
KEPT: Final = f"{results.PREFIX}/" + content_key("result", text_of(REGIONS))
#: the arms whose script names the kept path as built
FIXED: Final = {"claude_agent_sdk": KEPT, "kimi": KEPT}
#: Deep Agents reads the file it saved with its own ``read_file`` (the framework's own tool,
#: used as it is): no reader of the harness's answers it
OWN_READ_FILE: Final = ("deepagents", "react-deep")


class KeptPath(Reworded):
    """``read_file``'s arguments: the path the run keeps the regions at, found as the call is
    made (a content name)."""

    def worded(self) -> dict[str, Any]:
        from trellis import current

        kept = query.saved(current())
        return {"file_path": next(iter(kept), "/large_tool_results/none")}


#: the arms whose readers the harness answers (a function target keeps no result)
FRAMEWORKS: Final = [f for f in ARMS if f not in ("function", "openai-sandbox")]


@pytest.mark.parametrize(
    ("framework", "reader"),
    [
        (f, r)
        for f in FRAMEWORKS
        for r in (query.QUERY_RESULT, results.READ_FILE)
        if not (r == results.READ_FILE and f in OWN_READ_FILE)
    ],
)
async def test_a_reader_that_raises_fails_its_call_and_the_run_answers(
    tmp_path: Path, framework: str, reader: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*_: Any, **__: Any) -> Any:
        raise Unexpected("the reader broke")

    def unread(*_: Any, **__: Any) -> Any:
        raise Unexpected("the reader broke")

    args: Any
    if reader == query.QUERY_RESULT:
        monkeypatch.setattr(query, "run", broken)
        args = {"sql": "SELECT count(*) AS n FROM list_regions"}
    else:
        monkeypatch.setattr(results, "read", unread)
        fixed = FIXED.get(framework)
        args = KeptPath({}, again={}) if fixed is None else {"file_path": fixed}
    plan = [("list_regions", {}), (reader, args)]
    # a graph built by hand is offered the harness's readers only where it binds them
    bound: dict[str, Any] = {"harness_tools": True} if framework == "graph" else {}
    seen = Seen()
    async with Harness(config=Settings(files_url=(tmp_path / "files").as_uri())) as h:
        target, tools = await ARMS[framework](h, [list_regions], tmp_path, list(plan), **bound)
        wrapped = h.wrap(
            target, id=f"broken-{framework}", hooks=[seen], framework_options=options_of(target)
        )
        events = [e async for e in arm(wrapped, tools).stream("Count the regions", user="u1")]
    kinds = [e.type for e in events]
    assert RunEventType.RUN_ERROR not in kinds, [e.data for e in events][-4:]
    ended = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    failed = [d for d in ended if d.get("tool") == reader]
    assert failed and failed[-1]["status"] == ToolStatus.ERROR.value, ended
    assert "the reader broke" in str(failed[-1]["output"]), failed[-1]
    outcome = next(o for o in seen.outcomes if o.tool == reader)
    assert outcome.status is ToolStatus.ERROR and outcome.error_class == "Unexpected", outcome
    assert any(isinstance(e, Unexpected) for e in seen.errors), seen.errors
