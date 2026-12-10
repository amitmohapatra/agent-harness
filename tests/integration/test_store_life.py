"""What a run leaves on disk and in its stores, and what it keeps: its outputs reach the file
store before its working data goes; a store that does not answer fails the run and leaves its
outputs where a later attempt finds them; working data is removed however the run ends, and
the reaper removes what a dead process left, only on proof its owner is gone."""

from __future__ import annotations

from typing import Any

import pytest

from tests.integration.test_sandbox import Retrying
from tests.support.arm import arm
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, Runtime, Settings, sandbox
from trellis.contracts import RunStatus
from trellis.harness.files import scope
from trellis.harness.sandbox import OutputsNotKept


def _store_down(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The harness's file store does not answer until the list it returns is cleared."""
    put, down = harness.files.put, [OSError("the bucket did not answer")]

    async def putting(*args: Any, **more: Any) -> Any:
        if down:
            raise down[0]
        return await put(*args, **more)

    monkeypatch.setattr(harness.files, "put", putting)
    return down


async def _writes_an_output(input: str, agent: Runtime) -> Any:
    await agent.tools.call("sandbox_write", path="outputs/report.csv", content="n\n1\n")
    return "saved"


async def test_a_store_that_does_not_answer_fails_the_run_never_raising_into_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file store unreachable when a run that succeeded keeps its outputs: the run is not
    raised into, nor left running — it ends ``ERROR``, its error typed and saying the store did
    not keep the file (retryable: the store may answer again)."""
    harness = Harness(config=Settings(files_url=f"memory://down-{id(monkeypatch)}"))
    _store_down(harness, monkeypatch)
    agent = arm(harness.wrap(_writes_an_output, id="down"), [sandbox(FakeSandboxes()).tools()])
    result = await agent.run("save", user="u")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert (result.error.code, result.error.retryable) == (OutputsNotKept.code, True)
    assert "report.csv" in result.error.message and "did not answer" in result.error.message
    record = await harness.runs.get(result.run_id)
    assert record is not None and record.status is RunStatus.ERROR
    assert record.error is not None and record.error.code == OutputsNotKept.code
    await harness.aclose()


async def test_a_store_that_does_not_answer_leaves_the_outputs_for_the_attempt_that_keeps_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued run whose outputs the store did not take is run again by agent-runs: its sandbox
    is not deleted meanwhile, and the next attempt, the store answering, keeps the file."""
    provider = FakeSandboxes()
    async with Harness(
        config=Settings(files_url=f"memory://again-{id(provider)}"), runs=Retrying()
    ) as h:
        down = _store_down(h, monkeypatch)
        agent = arm(h.wrap(_writes_an_output, id="again"), [sandbox(provider).tools()])
        handle = await agent.start("save", user="u")
        assert await h.worker([agent]).run_once()
        await h.writes.drain()
        assert (await handle.status()).status is RunStatus.QUEUED
        assert [call for call, _ in provider.calls] == ["create"]  # not deleted
        down.clear()
        assert await h.worker([agent]).run_once()
        done = await handle.result(wait=5)
        assert done.answer == "saved"
        record = await h.runs.get(handle.id)
        assert record is not None
        folder = scope("default", "u", record.thread_id or handle.id, handle.id)
        assert await h.files.read(folder, "report.csv") == b"n\n1\n"
    assert [call for call, _ in provider.calls] == ["create", "attach", "delete"]
