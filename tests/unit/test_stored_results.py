"""A large result is stored by reference as the run saves (``Journal.save``): its text zstd
in parts, each an artifact of the run store under its per-artifact bound; the journal keeps
only its :class:`ResultRef` — and any worker reads it back, whole, from the store."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.integration.test_results_across_turns import said
from tests.support.arm import arm
from tests.support.models import ScriptedChat
from tests.unit.test_journal import _run, _saved
from trellis import Harness, ReAct, Settings, tool
from trellis.contracts import RunStart, RunStatus
from trellis.harness import journal as journal_module
from trellis.harness.journal import Journal, ResultPartError, content_key, stored_text
from trellis.harness.runs import LocalRuns
from trellis.harness.tools import query, results
from trellis.runs.payloads import aencode

PATH = "/large_tool_results/abc123"


def large(chars: int) -> str:
    return json.dumps([{"n": n, "s": "x" * 40} for n in range(chars // 50)])


def payload_bytes(tmp_path: Path) -> int:
    return sum(f.stat().st_size for f in tmp_path.rglob("*.json.zst"))


def test_a_result_is_stored_by_reference_past_the_limit_the_model_reads_whole() -> None:
    assert journal_module.STORED_CHARS == results.MAX_CHARS


async def test_a_large_result_is_a_reference_in_the_journal_and_reads_back_whole(
    tmp_path: Path,
) -> None:
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    text = large(results.MAX_CHARS + 1_000)
    journal.results[PATH] = text
    checkpoint = await _saved(journal, runs, run_id)
    ref = journal.stored[PATH]
    assert (ref.ref, ref.size, len(ref.parts)) == ("abc123", len(text), 1)
    assert PATH not in journal.dump()["results"]
    assert payload_bytes(tmp_path) < 2_000, "the journal holds the reference, not the text"
    resumed = await Journal.read(checkpoint, runs.artifacts, tenant="acme")
    assert resumed.results == {} and resumed.stored[PATH] == ref
    assert await stored_text(runs.artifacts, resumed.stored[PATH], tenant="acme") == text


async def test_a_small_result_stays_in_the_journal_as_before(tmp_path: Path) -> None:
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    journal.results[PATH] = "a,b\n1,2\n1,2\n1,2\n1,2\n1,2\n"
    checkpoint = await _saved(journal, runs, run_id)
    assert journal.stored == {}
    resumed = await Journal.read(checkpoint, runs.artifacts, tenant="acme")
    assert resumed.results == journal.results


async def test_a_result_past_a_parts_bound_is_stored_in_parts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal_module, "PART_BYTES", 1_000)
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    text = "".join(f"{n:08x}" for n in range(20_000))  # little to compress away
    journal.results[PATH] = text
    await _saved(journal, runs, run_id)
    ref = journal.stored[PATH]
    assert len(ref.parts) >= 3 and all((p.size_bytes or 0) <= 1_000 for p in ref.parts)
    assert await stored_text(runs.artifacts, ref, tenant="acme") == text
    journal.results["/large_tool_results/other"] = "y" * 100
    await _saved(journal, runs, run_id)
    assert journal.stored[PATH] is ref, "stored once"


async def test_a_missing_or_corrupt_part_is_a_typed_error_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal_module, "PART_BYTES", 1_000)
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    journal.results[PATH] = "".join(f"{n:08x}" for n in range(20_000))
    await _saved(journal, runs, run_id)
    ref = journal.stored[PATH]
    tenant, data = runs._artifacts[ref.parts[1].artifact_id]
    runs._artifacts[ref.parts[1].artifact_id] = (tenant, data[:-10] + b"0123456789")
    with pytest.raises(ResultPartError, match=r"abc123 has its part 2 corrupt"):
        await stored_text(runs.artifacts, ref, tenant="acme")
    runs._artifacts[ref.parts[1].artifact_id] = (tenant, data)
    del runs._artifacts[ref.parts[2].artifact_id]
    with pytest.raises(ResultPartError, match=r"abc123 is missing its part 3"):
        await stored_text(runs.artifacts, ref, tenant="acme")


async def test_a_result_the_store_did_not_take_stays_in_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)

    async def refused(*_: Any, **__: Any) -> Any:
        raise OSError("the store is out of reach")

    monkeypatch.setattr(runs.artifacts, "upload", refused)
    journal = Journal()
    text = large(results.MAX_CHARS + 1_000)
    journal.results[PATH] = text
    checkpoint = await _saved(journal, runs, run_id)
    assert journal.stored == {} and "abc123" in caplog.text
    resumed = await Journal.read(checkpoint, runs.artifacts, tenant="acme")
    assert resumed.results[PATH] == text, "kept as before: never lost"


async def test_twelve_megabytes_saved_by_reference(tmp_path: Path) -> None:
    runs = LocalRuns(payload_root=tmp_path / "by_ref")
    run_id = await _run(runs)
    journal = Journal()
    journal.results[PATH] = "".join(f"{n:08x}" for n in range(12 * 2**20 // 8))
    await _saved(journal, runs, run_id)
    after = payload_bytes(tmp_path / "by_ref")
    whole = journal.model_dump(mode="json", exclude_none=True)  # as it was saved before
    inline = len(await aencode({"$r": whole}))
    print(
        f"\n12 MB result: journal payload {inline} bytes inline, {after} by reference"
    )  # measured
    assert after < 2_000 < inline


BIG = "sku,stock\n" + "\n".join(f"S{n:06d},{n % 13}" for n in range(12_000))


@tool(side_effects="read")
def stock_list() -> str:
    """Every SKU's stock."""
    return BIG


async def test_another_server_on_the_same_store_queries_a_stored_result() -> None:
    """Two turns on servers of their own (another harness on the same run store, holding
    nothing of the first): the second reads the first's stored result from its parts."""
    path = f"{results.PREFIX}/{content_key('result', BIG)}"
    sql = "SELECT count(*) AS low FROM result WHERE stock < 2"
    turns: list[Any] = [
        ("stock_list", {}),
        "saved",
        ("query_result", {"file_path": path, "sql": sql}),
        "counted",
    ]
    model = ScriptedChat(turns)
    runs = LocalRuns()
    ended = []
    for asked in ("list", "low?"):
        async with Harness(config=Settings(), runs=runs) as harness:
            target = ReAct(system_prompt="s", model=model)
            agent = arm(harness.wrap(target, id="kept", without={"memory"}), [stock_list])
            ended.append(await agent.run(asked, user="ada", thread="t1"))
            assert ended[-1].status is RunStatus.SUCCESS, ended[-1].error
    low = sum(1 for n in range(12_000) if n % 13 < 2)
    assert f"low\\n{low}" in said(model)
    record = await runs.get(ended[0].run_id)
    assert record is not None
    kept = await Journal.read(record.checkpoint, runs.artifacts, tenant=record.tenant_id)
    ref = kept.result_refs[path]
    assert kept.results == {} and ref.parts and ref.tool == "stock_list"
    async with Harness(config=Settings(), runs=runs) as other:  # holding nothing of either
        tenant, run_id = record.tenant_id, ended[0].run_id
        assert await results.stored(other, tenant, run_id, ref.ref or "") == BIG
        assert await results.stored(other, tenant, run_id, "0" * 24) is None
        assert await results.stored(other, tenant, "run_none", ref.ref or "") is None
    await runs.aclose()


async def test_a_result_still_in_the_journal_is_read_from_it(tmp_path: Path) -> None:
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    journal.results[PATH] = "a,b\n1,2\n"
    checkpoint = await _saved(journal, runs, run_id)

    async def got(_: str, *, tenant: str) -> Any:
        return SimpleNamespace(checkpoint=checkpoint)

    harness = SimpleNamespace(agents={}, runs=SimpleNamespace(get=got, artifacts=runs.artifacts))
    assert await results.stored(harness, "acme", run_id, "abc123") == "a,b\n1,2\n"


async def test_a_run_working_here_is_read_as_it_keeps_its_results_now(tmp_path: Path) -> None:
    """A result kept since the run's last save is in no saved journal: a screen paging it right
    after it is shown reads it from the run working in this process."""
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    journal.results[PATH] = "kept since the last save"
    runtime = SimpleNamespace(replay=SimpleNamespace(journal=journal), tenant="acme")
    agent = SimpleNamespace(running={run_id: runtime})
    harness = SimpleNamespace(agents={"a": agent}, runs=runs)
    assert await results.stored(harness, "acme", run_id, "abc123") == "kept since the last save"
    assert await results.stored(harness, "globex", run_id, "abc123") is None, "not its tenant's"
    assert await results.stored(harness, "acme", run_id, "0" * 6) is None


async def test_a_run_resumed_on_another_worker_reads_its_own_stored_result(tmp_path: Path) -> None:
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    text = large(results.MAX_CHARS + 1_000)
    journal.results[PATH] = text
    checkpoint = await _saved(journal, runs, run_id)
    resumed = await Journal.read(checkpoint, runs.artifacts, tenant="acme")
    runtime = SimpleNamespace(
        replay=SimpleNamespace(journal=resumed),
        agent=SimpleNamespace(harness=SimpleNamespace(runs=runs)),
        tenant="acme",
        earlier_results={},
        results_gone={},
    )
    assert await query.kept_result(runtime, PATH) == text
    assert resumed.results[PATH] == text and PATH not in resumed.dump()["results"]
    assert query.tables(runtime) == {PATH: "result_1"}


async def test_parts_that_do_not_make_the_text_are_a_typed_error_without_checksums(
    tmp_path: Path,
) -> None:
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    journal.results[PATH] = large(results.MAX_CHARS + 1_000)
    await _saved(journal, runs, run_id)
    ref = journal.stored[PATH]
    bare = ref.model_copy(
        update={"parts": [p.model_copy(update={"checksum": None}) for p in ref.parts]}
    )
    tenant, data = runs._artifacts[ref.parts[0].artifact_id]
    runs._artifacts[ref.parts[0].artifact_id] = (tenant, data[:-4] + b"\0\0\0\0")
    with pytest.raises(ResultPartError, match=r"abc123 reads back corrupt"):
        await stored_text(runs.artifacts, bare, tenant="acme")


async def test_a_store_that_fails_part_way_leaves_no_second_copy_when_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A part the store refused leaves the parts before it as artifacts of the run (they go
    with its other artifacts, at the store's retention); the next save stores the result
    again, and the parts already there are the same bytes: stored once (the store names
    artifacts by their bytes per run, as agent-runs answers a repeat with the first)."""
    monkeypatch.setattr(journal_module, "PART_BYTES", 1_000)
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    upload = runs.artifacts.upload
    calls = 0

    async def flaky(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("the store is out of reach")
        return await upload(*args, **kwargs)

    monkeypatch.setattr(runs.artifacts, "upload", flaky)
    journal = Journal()
    text = "".join(f"{n:08x}" for n in range(20_000))
    journal.results[PATH] = text
    await _saved(journal, runs, run_id)
    assert journal.stored == {} and "abc123" in caplog.text
    journal.results["/large_tool_results/b"] = "y"  # the next step's save
    await _saved(journal, runs, run_id)
    ref = journal.stored[PATH]
    parts = {a for a in runs._run_artifacts[run_id] if a.startswith("art_")}
    assert len(parts) == len(ref.parts), "no part stored twice"
    assert await stored_text(runs.artifacts, ref, tenant="acme") == text


async def test_a_stored_result_is_read_only_by_its_runs_tenant_and_exact_ref(
    tmp_path: Path,
) -> None:
    """``results.stored`` reads the result a run's own journal names, by its run's tenant: a
    ref is a key of that journal, never a path — another tenant, another run's ref or a ref
    of path characters reads nothing (the routes check the run's user: ``_own_run``)."""
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    journal = Journal()
    text = large(results.MAX_CHARS + 1_000)
    journal.results[PATH] = text
    checkpoint = await _saved(journal, runs, run_id)
    await runs.finish(
        run_id, RunStatus.SUCCESS, tenant="acme", keep_checkpoint=True, checkpoint=checkpoint
    )
    other = await runs.start(
        RunStart(run_id="run_other", tenant_id="acme", agent_id="a", user_id="v", input="x"),
        queue=False,
    )
    harness = SimpleNamespace(agents={}, runs=runs)
    assert await results.stored(harness, "acme", run_id, "abc123") == text
    assert await results.stored(harness, "globex", run_id, "abc123") is None
    assert await results.stored(harness, "acme", other.run_id, "abc123") is None
    for forged in ("../abc123", "abc123/../abc123", "/large_tool_results/abc123", "", "*"):
        assert await results.stored(harness, "acme", run_id, forged) is None, forged


#: What main (7be12254) saved of a run's kept results, as its ``Journal.dump`` wrote them: a
#: result inline, and one an earlier turn handed on whole as one artifact (no parts).
MAIN_SAVED: dict[str, Any] = {
    "results": {"/large_tool_results/inline1": "INLINE"},
    "result_refs": {
        "/large_tool_results/handed1": {
            "run_id": "run_old",
            "artifact": {
                "artifact_id": "art_old1",
                "type": "blob",
                "mime_type": "text/plain",
                "size_bytes": 5,
                "created_at": "2026-12-01T00:00:00Z",
                "metadata": {},
            },
            "tool": "stock_list",
        }
    },
}


async def test_a_journal_main_saved_is_read_and_its_results_found(tmp_path: Path) -> None:
    runs = LocalRuns(payload_root=tmp_path)
    run_id = await _run(runs)
    old = await runs.artifacts.upload(run_id, b"a,b\n1,2\n", tenant="acme")
    saved = json.loads(json.dumps(MAIN_SAVED).replace("art_old1", old.artifact_id))
    inline = large(results.MAX_CHARS + 1_000)
    saved["results"]["/large_tool_results/inline1"] = inline
    journal = Journal.model_validate(saved)
    assert journal.stored == {} and journal.results["/large_tool_results/inline1"] == inline
    handed = journal.result_refs["/large_tool_results/handed1"]
    assert await stored_text(runs.artifacts, handed, tenant="acme") == "a,b\n1,2\n"
    checkpoint = await _saved(journal, runs, run_id)  # a new server saves it: by reference now
    resumed = await Journal.read(checkpoint, runs.artifacts, tenant="acme")
    assert list(resumed.stored) == ["/large_tool_results/inline1"]
    ref = resumed.stored["/large_tool_results/inline1"]
    assert await stored_text(runs.artifacts, ref, tenant="acme") == inline
