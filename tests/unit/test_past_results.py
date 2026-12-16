"""``query_result(results=[...])``: past tool results, named by the reference an earlier
conversation's steps list gives (``result msg_...``), loaded as tables ``t1``, ``t2``… beside
the run's own, read through the memory service's message read (its own audience rules) — a
join across chats with exact numbers; another user's refused; one deleted said; the limits;
and where each table came from, dated, for the explanation."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.memory import FakeMemoryService
from trellis.harness import runtime as runtime_module
from trellis.harness.clients.memory import RunMemory
from trellis.harness.journal import Journal
from trellis.harness.tools import query, results

#: Monday's list (an earlier chat's whole result) and today's stock (this run's).
MONDAY = "sku,units\n" + "\n".join(f"S{n},{100 - n}" for n in range(30))
TODAY = "sku,stock\n" + "\n".join(f"S{n},{n * 2}" for n in range(30))


class Run:
    """A run in progress, as ``tools.query`` reads it: its journal and its memory."""

    def __init__(self, journal: Journal, memory: RunMemory) -> None:
        self.replay = SimpleNamespace(journal=journal)
        self.toolbox: dict[str, object] = {}
        self.native: dict[str, object] = {}
        self.run_memory = memory
        self.frontend = None


@pytest.fixture
def service() -> FakeMemoryService:
    return FakeMemoryService()


def _said(service: FakeMemoryService, user: str, content: str) -> str:
    """A tool result said in ``user``'s earlier chat: its message id."""
    ctx = service.client().bind(tenant_id="acme", user_id=user, thread_id=f"thr_{user}")
    message = {"role": "TOOL", "kind": "INTERNAL", "content": content, "tool_call_id": "c1"}
    asyncio.run(ctx.history.add([message]))
    return next(
        m["message_id"] for t in service.threads.values() for m in t if m["content"] == content
    )


@pytest.fixture
def run(service: FakeMemoryService) -> Iterator[Run]:
    ctx = service.client().bind(tenant_id="acme", user_id="ann", thread_id="thr_new")
    made = Run(Journal(), RunMemory(None, ctx))  # type: ignore[arg-type]
    token = runtime_module._current.set(made)  # type: ignore[arg-type]
    yield made
    runtime_module._current.reset(token)


def ask(**args: Any) -> str:
    return asyncio.run(query.query(args))


def test_a_past_result_joins_this_runs_with_exact_numbers(
    run: Run, service: FakeMemoryService
) -> None:
    ref = _said(service, "ann", MONDAY)
    path = results.keep(TODAY)
    assert path is not None
    sql = (
        "SELECT t1.sku, t1.units, result.stock, t1.units - result.stock AS gap FROM t1 "
        "JOIN result USING (sku) ORDER BY t1.units DESC LIMIT 2"
    )
    said = ask(file_path=path, sql=sql, results=[ref])
    assert said.endswith("sku,units,stock,gap\nS0,100,0,100\nS1,99,2,97"), said
    # where t1 came from, dated: what an explanation names
    assert said.startswith(f"t1 is past result {ref}, said 2026-"), said


def test_past_results_alone_need_no_file(run: Run, service: FakeMemoryService) -> None:
    """A new chat keeps no result of its own: the past one is the table, ``result`` too."""
    ref = _said(service, "ann", MONDAY)
    sql = "SELECT sku, units FROM t1 ORDER BY units DESC LIMIT 1 OFFSET 6"
    assert ask(sql=sql, results=[ref]).endswith("sku,units\nS6,94")
    assert ask(sql="SELECT count(*) AS n FROM result", results=[ref]).endswith("n\n30")


def test_a_past_result_named_as_the_context_names_it_is_that_result(
    run: Run, service: FakeMemoryService
) -> None:
    """The memory context lists an earlier chat's result as ``result msg_...``, and the tool's
    own schema writes it so: given whole, with the word, it is the same result — it was looked
    up with the word in its id, not found, and said to be "no longer kept (deleted, or past
    its retention)", which the model told the user (``hist-long-01`` on a graph built by
    hand)."""
    ref = _said(service, "ann", MONDAY)
    sql = "SELECT sku, units FROM t1 ORDER BY units DESC LIMIT 1 OFFSET 6"
    for given in (f"result {ref}", f" Result {ref} ", f"`{ref}`"):
        said = ask(sql=sql, results=[given])
        assert said.endswith("sku,units\nS6,94"), said
        assert said.startswith(f"t1 is past result {ref}, said 2026-"), said


def test_a_past_result_given_with_a_path_it_never_had_is_still_the_table(
    run: Run, service: FakeMemoryService
) -> None:
    """Deep Agents' saved-result path guessed for a past result (``file_path=
    "/large_tool_results/<its id>"`` beside ``results=[<its id>]``, the all-adapter run's
    hist-long-01): no run keeps that path, the id names what to load, so it is ``result``."""
    ref = _said(service, "ann", MONDAY)
    sql = "SELECT sku, units FROM result ORDER BY units DESC LIMIT 1 OFFSET 6"
    said = ask(file_path=f"/large_tool_results/{ref}", sql=sql, results=[ref])
    assert said.endswith("sku,units\nS6,94"), said
    # a path that is not the result it names is still not found
    other = ask(file_path="/large_tool_results/msg_other", sql=sql, results=[ref])
    assert other.startswith("Error: File '/large_tool_results/msg_other' not found"), other


def test_another_users_result_is_refused(run: Run, service: FakeMemoryService) -> None:
    ref = _said(service, "bob", MONDAY)
    said = ask(sql="SELECT * FROM t1", results=[ref])
    assert said == (
        f"Error: past result {ref} is refused: it is not this user's to read. Nothing was run."
    )


def test_a_deleted_result_is_said_plainly(run: Run) -> None:
    said = ask(sql="SELECT * FROM t1", results=["msg_404"])
    assert said == (
        "Error: past result msg_404 is no longer kept (deleted, or past its retention): "
        "call the tool again. Nothing was run."
    )


def test_the_limits_hold_for_past_results(
    run: Run, service: FakeMemoryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = _said(service, "ann", MONDAY)
    many = [ref] * (query.PAST_RESULTS + 1)
    assert "results names at most" in ask(sql="SELECT 1", results=many)
    # sql alone: the figures it names, computed; no table is ``result`` then
    assert ask(sql="SELECT round(1250.50 / 37, 2) AS per_unit") == "per_unit\n33.8"
    assert "there is no table result" in ask(sql="SELECT * FROM result")
    monkeypatch.setattr(query, "LOAD_CHARS", len(MONDAY))  # exactly what a query loads
    assert ask(sql="SELECT 1 AS one", results=[ref]).endswith("\none\n1")
    monkeypatch.setattr(query, "LOAD_CHARS", len(MONDAY) - 1)
    assert "more than a query here loads" in ask(sql="SELECT 1", results=[ref])


def test_a_ref_to_what_is_no_tool_result_is_said(run: Run, service: FakeMemoryService) -> None:
    ctx = service.client().bind(tenant_id="acme", user_id="ann", thread_id="thr_ann")
    asyncio.run(ctx.history.add([{"role": "ASSISTANT", "content": "S0 leads."}]))
    [said] = [m["message_id"] for t in service.threads.values() for m in t]
    assert ask(sql="SELECT 1", results=[said]) == (
        f"Error: {said} is not a tool's result. Nothing was run."
    )


def test_the_description_numbers_the_tables_as_the_query_does(
    run: Run, service: FakeMemoryService
) -> None:
    """What ``results`` is told of its tables is what a query names them: the n-th ``t<n>``
    with ``file_path`` (whose table is ``result``) or without it (``t1`` is ``result`` too) —
    in r5, models given a ``file_path`` counted it as ``t1`` and asked for a ``t3`` of two."""
    told = query.QUERY_RESULT_SCHEMA["properties"]["results"]["description"]
    assert "The n-th is table t<n>, with or without file_path" in told, told
    assert "result is file_path's table, else t1" in told, told
    first, second = _said(service, "ann", MONDAY), _said(service, "ann", TODAY)
    path = results.keep("sku,price\n" + "\n".join(f"S{n},{n + 5}" for n in range(30)))
    assert path is not None
    sql = (
        "SELECT max(t1.units) AS a, max(t2.stock) AS b, max(result.price) AS c FROM t1, t2, result"
    )
    assert ask(file_path=path, sql=sql, results=[first, second]).endswith("a,b,c\n100,58,34")
    sql = (
        "SELECT max(t1.units) AS a, max(t2.stock) AS b, max(result.units) AS c FROM t1, t2, result"
    )
    assert ask(sql=sql, results=[first, second]).endswith("a,b,c\n100,58,100")


def test_ids_are_never_given_as_a_usable_example() -> None:
    """The description's example id is a placeholder, and an id is one shown, never made up:
    in r5, ``result msg_category`` was written in the example's own shape."""
    told = query.QUERY_RESULT_SCHEMA["properties"]["results"]["description"]
    assert "msg_..." not in told and "result msg_<id>" in told, told
    assert "never made up" in told, told


def test_no_memory_no_past_results(run: Run) -> None:
    run.run_memory = None  # type: ignore[assignment]
    said = ask(sql="SELECT 1", results=["msg_1"])
    assert said == "Error: past results are read from memory, which this run does not have."


def test_no_memory_a_ref_is_said_with_the_runs_own_tables(run: Run) -> None:
    """A run with no memory that keeps results answers a ref it cannot read with its tables:
    in r5, ``results=["t1", "t2"]`` got only that memory is off, and no table to use."""
    run.run_memory = None  # type: ignore[assignment]
    assert results.keep(TODAY) is not None
    said = ask(sql="SELECT 1", results=["t1"])
    assert said == (
        "Error: t1 is no past result (results takes the ids and addresses of past results, not a table's name). This run's own results are tables already: result_1; "
        "name them in the SQL, with no results entry. Nothing was run."
    ), said


def test_the_refs_a_context_names_are_found() -> None:
    """Read from the steps lists the memory context renders: the service's own format."""
    text = '  1. sales_summary(group_by="sku"): ok, result msg_01ABC\n  2. x(): result msg_7'
    assert query.past_refs(text) == ("msg_01ABC", "msg_7")
    assert query.past_refs("no steps here") == ()


def test_a_path_this_run_keeps_given_as_a_result_is_that_table(
    run: Run, service: FakeMemoryService
) -> None:
    """A model that names this run's own kept path in ``results`` gets that result as the
    table, beside a past one: never sent to memory, never refused."""
    ref = _said(service, "ann", MONDAY)
    path = results.keep(TODAY)
    assert path is not None
    sql = "SELECT t1.units - t2.stock AS gap FROM t1 JOIN t2 USING (sku) WHERE sku = 'S1'"
    said = ask(sql=sql, results=[ref, path])
    assert said.endswith("gap\n97"), said
    assert f"t2 is this run's result {path}" in said
    # t2 is this query's name alone: a data reference takes the ref, never t2
    ref_of = path.rsplit("/", 1)[-1]
    assert f"(t2 names it in this query alone: a data reference takes its ref {ref_of}" in said


def test_a_table_this_run_keeps_given_by_its_name_as_a_result_is_that_table(
    run: Run, service: FakeMemoryService
) -> None:
    """A model that names this run's own table in ``results`` — the name its tool message gave
    (``Its rows are the table sales_summary_3``) — gets that result, never memory's "no longer
    kept: call the tool again" (which sent Haiku back to fetch the same rows again and again
    until its steps ran out: the gate's ``bf1-analytics-02``)."""
    run.kept_from = {}  # type: ignore[attr-defined]
    first = results.keep(MONDAY, tool="sales_summary")
    second = results.keep(TODAY, tool="sales_summary")
    assert first is not None and second is not None
    names = query.tables(run)
    assert (names[first], names[second]) == ("sales_summary", "sales_summary_2")
    sql = "SELECT t1.units - t2.stock AS gap FROM t1 JOIN t2 USING (sku) WHERE sku = 'S1'"
    said = ask(file_path=first, sql=sql, results=["sales_summary", "sales_summary_2"])
    assert said.endswith("gap\n97"), said
    assert f"t2 is this run's result {second}" in said
    # the id its path ends with names it too
    said = ask(file_path=first, sql=sql, results=["sales_summary", second.rsplit("/", 1)[-1]])
    assert said.endswith("gap\n97"), said
    # a name memory does not know either: the run's own tables said, not "call the tool again"
    said = ask(file_path=first, sql=sql, results=["sku_catalog_2"])
    assert said == (
        "Error: sku_catalog_2 is no past result (results takes the ids and addresses of past results, not a table's name). This run's own results are tables already: "
        "sales_summary, sales_summary_2; name them in the SQL, with no results entry. Nothing was run."
    )


def test_an_earlier_turns_kept_path_given_as_a_result_is_said_to_be_that_turns(
    run: Run, service: FakeMemoryService
) -> None:
    """A kept path an earlier turn of the chat handed on (``Runtime.earlier_results``), named in
    ``results``, is that turn's result, said so with its run and fetch time — never "this run's"
    (it is no result of this run)."""
    from datetime import UTC, datetime

    from trellis.contracts import ArtifactRef
    from trellis.harness.journal import ResultRef

    ref = _said(service, "ann", MONDAY)
    path = "/large_tool_results/earlier"
    run.earlier_results = {path: TODAY}  # type: ignore[attr-defined]
    artifact = ArtifactRef(artifact_id="a1", type="file", uri="mem://a1")
    fetched = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    run.replay.journal.result_refs = {
        path: ResultRef(run_id="run_before", artifact=artifact, fetched_at=fetched)
    }
    sql = "SELECT t1.units - t2.stock AS gap FROM t1 JOIN t2 USING (sku) WHERE sku = 'S1'"
    said = ask(sql=sql, results=[ref, path])
    assert said.endswith("gap\n97"), said
    assert "this run's" not in said, said
    assert (
        f"t2 is an earlier turn's result {path} (run run_before), fetched Thu 2026-10-01 09:00:00 UTC"
        in said
    ), said


def test_a_kept_result_named_by_the_path_the_model_was_told_is_that_table(
    run: Run, tmp_path: Any
) -> None:
    """A CLI's model is told its kept result at a file in its own folder (``told_path``):
    named in ``results`` by that path, as ``file_path`` takes it, it is that result — never
    "past results are read from memory" (Claude's ``bf2-mixed-03``, a run with no memory);
    the result's own name too; a path that names nothing is still refused."""
    run.run_memory = None  # type: ignore[assignment]
    folder = tmp_path / query.KEPT_FOLDER
    run.results_folder = str(folder)  # type: ignore[attr-defined]
    first, second = results.keep(MONDAY), results.keep(TODAY)
    assert first is not None and second is not None
    told = query.told_path(second, run)
    assert told.startswith(str(folder)), told
    sql = "SELECT result.units - t1.stock AS gap FROM result JOIN t1 USING (sku) WHERE sku = 'S1'"
    for given in (told, second):
        said = ask(file_path=query.told_path(first, run), sql=sql, results=[given])
        assert said.endswith("gap\n97"), said
        assert f"t1 is this run's result {second}" in said, said
    said = ask(sql="SELECT 1", results=[f"{folder}/nothing"])
    assert said == (
        f"Error: {folder}/nothing is no past result (results takes the ids and addresses of past results, not a table's name). This run's own results are tables already: "
        "result_1, result_2; name them in the SQL, with no results entry. Nothing was run."
    ), said
