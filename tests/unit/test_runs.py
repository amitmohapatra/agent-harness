"""The in-process run store, ``LocalRuns``: the same behaviour as agent-runs (whose client,
``trellis.runs.RunsClient``, is tested in its SDK), and both are the harness's ``RunStore``."""

from __future__ import annotations

import asyncio
import gc
import tempfile
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from trellis import Harness, Settings
from trellis.contracts import (
    AgentError,
    ErrorCategory,
    Interrupt,
    InterruptDecision,
    InterruptResolution,
    RunRecord,
    RunStart,
    RunStatus,
    ScheduleSpec,
)
from trellis.harness import runs as local_runs
from trellis.harness.identity import Identity
from trellis.harness.runs import LocalRuns
from trellis.runs import ConflictError, Lease, LeaseLostError, NotFoundError


def test_each_named_cadence_fires_as_agent_runs_fires_it() -> None:
    """docs/runs.md: ``hourly``, ``daily``, ``weekly``, ``weekdays`` (local midnight; weekly on
    Monday) and ``manual``, which never fires on its own."""
    from datetime import UTC, datetime

    from trellis.contracts import ScheduleSpec
    from trellis.harness.runs import _next_fire

    friday = datetime(2026, 11, 13, 10, 30, tzinfo=UTC)
    expected = {
        "hourly": datetime(2026, 11, 13, 11, 0, tzinfo=UTC),
        "daily": datetime(2026, 11, 14, 0, 0, tzinfo=UTC),
        "weekly": datetime(2026, 11, 16, 0, 0, tzinfo=UTC),
        "weekdays": datetime(2026, 11, 16, 0, 0, tzinfo=UTC),
        "manual": None,
    }
    for cadence, fires in expected.items():
        spec = ScheduleSpec(
            tenant_id="t", agent_id="a", name="n", cadence=cadence, on_behalf_of="u"
        )
        assert _next_fire(spec, friday) == fires, cadence
    tuesday = datetime(2026, 11, 17, 10, 30, tzinfo=UTC)
    spec = ScheduleSpec(tenant_id="t", agent_id="a", name="n", cadence="weekdays", on_behalf_of="u")
    assert _next_fire(spec, tuesday) == datetime(2026, 11, 18, 0, 0, tzinfo=UTC)


def start(run_id: str = "run_1", agent: str = "a", tenant: str = "t") -> RunStart:
    return RunStart(run_id=run_id, tenant_id=tenant, agent_id=agent, user_id="u", input="hi")


def interrupt(run_id: str = "run_1") -> Interrupt:
    return Interrupt(
        interrupt_id=f"{run_id}.1.1",
        tenant_id="t",
        run_id=run_id,
        question="ok?",
        assignee="role:ops",
    )


def resolution(run_id: str = "run_1") -> InterruptResolution:
    return InterruptResolution(
        interrupt_id=f"{run_id}.1.1", run_id=run_id, decision=InterruptDecision.ANSWER, answer="yes"
    )


async def inbox(runs: LocalRuns, assignee: str | None) -> list[str]:
    listed = runs.iterate(status=RunStatus.PAUSED, assignee=assignee, tenant="t")
    return [summary.run_id async for summary in listed]


# --------------------------------------------------------------------------- in process
async def test_a_run_moves_through_the_contract_state_machine() -> None:
    runs = LocalRuns()
    assert (await runs.start(start())).status is RunStatus.RUNNING
    assert (await runs.start(start())).status is RunStatus.RUNNING  # idempotent
    paused = await runs.pause(interrupt(), checkpoint={"answers": {}})
    assert paused.status is RunStatus.PAUSED and paused.checkpoint == {"answers": {}}
    [waiting] = [s async for s in runs.iterate(status=RunStatus.PAUSED, assignee="role:ops")]
    assert (waiting.run_id, waiting.assignee, waiting.status) == (
        "run_1",
        "role:ops",
        paused.status,
    )
    assert await inbox(runs, "role:other") == []
    assert await inbox(runs, None) == ["run_1"]
    answer = resolution()
    resumed = await runs.resume(answer, tenant="t")
    assert resumed.status is RunStatus.RUNNING and resumed.attempt == 2
    assert resumed.last_resolution == answer and resumed.checkpoint == {"answers": {}}
    done = await runs.finish("run_1", RunStatus.SUCCESS, output="ok", tenant="t")
    assert done.final and done.output == "ok" and done.checkpoint is None
    with pytest.raises(ConflictError) as refused:
        await runs.finish("run_1", RunStatus.ERROR)
    assert (refused.value.code, refused.value.status) == ("CONFLICT", 409)


async def test_an_answer_to_another_question_is_refused() -> None:
    runs = LocalRuns()
    await runs.start(start())
    await runs.pause(interrupt())
    wrong = resolution().model_copy(update={"interrupt_id": "run_1.1.9"})
    with pytest.raises(ConflictError):
        await runs.resume(wrong)


async def test_queued_runs_are_claimed_once_by_agent_and_leases_expire() -> None:
    runs = LocalRuns()
    await runs.start(start("run_a", agent="a"), queue=True)
    await runs.start(start("run_b", agent="b"), queue=True)
    claimed = await runs.claim("w1", ["b"], lease_seconds=30)
    assert claimed is not None and claimed.run.run_id == "run_b"
    assert claimed.run.status is RunStatus.RUNNING
    assert (claimed.lease.run_id, claimed.lease.worker_id) == ("run_b", "w1")
    assert await runs.claim("w2", ["b"], lease_seconds=30) is None
    lease = await runs.heartbeat("run_b", "w1", lease_seconds=30, tenant="t")
    assert isinstance(lease, Lease) and lease.worker_id == "w1"
    with pytest.raises(LeaseLostError) as lost:
        await runs.heartbeat("run_b", "w2", lease_seconds=30)
    assert not isinstance(lost.value, ConflictError)  # a lost lease is never a conflict
    assert (lost.value.code, lost.value.status) == ("LEASE_LOST", 409)
    lapsed = await runs.claim("w1", ["a"], lease_seconds=-1)  # a lease already over
    assert lapsed is not None
    await runs.heartbeat("run_a", "w1", lease_seconds=-1, checkpoint={"calls": {"k": ["done"]}})
    again = await runs.claim("w3", ["a"])
    assert again is not None and again.run.run_id == "run_a" and again.run.attempt == 2
    assert again.run.checkpoint == {"calls": {"k": ["done"]}}  # progress survives the lapse
    await runs.heartbeat("run_a", "w3")  # no checkpoint: the one there is kept
    kept = await runs.get("run_a")
    assert kept is not None and kept.checkpoint == {"calls": {"k": ["done"]}}


async def test_a_run_kept_in_its_callers_process_is_held_and_ended_once_the_hold_lapses() -> None:
    """As agent-runs holds it: a heartbeat on a run started ``RUNNING`` holds it for the
    ``worker_id``, fencing none of its caller's writes; another holder's hold in force is a
    lost lease; a pause lets go of it; and once a hold lapses the next sweep (at a claim, as for
    a lapsed lease) ends the run ``ERROR``, never queueing it."""
    runs = LocalRuns()
    await runs.start(start("run_held"))
    await runs.start(start("run_paused"))
    await runs.start(start("run_kept"))
    lease = await runs.heartbeat("run_held", "p1", lease_seconds=-1, checkpoint={"calls": {}})
    assert (lease.run_id, lease.worker_id, lease.cancel_requested) == ("run_held", "p1", False)
    held = await runs.get("run_held")
    assert held is not None and held.checkpoint == {"calls": {}}
    await runs.heartbeat("run_kept", "p2", lease_seconds=60)
    with pytest.raises(LeaseLostError):  # p2's hold is in force
        await runs.heartbeat("run_kept", "p1")
    await runs.heartbeat("run_paused", "p1", lease_seconds=-1)
    await runs.pause(interrupt("run_paused"))  # no worker named: holding fences nothing
    with pytest.raises(LeaseLostError):
        await runs.heartbeat("run_paused", "p1")  # nothing to hold while it waits

    assert await runs.claim("w", ["a"]) is None
    ended = await runs.get("run_held")
    assert ended is not None and ended.status is RunStatus.ERROR and ended.error is not None
    assert (ended.error.code, ended.error.retryable) == ("holder_lost", False)
    assert "its holder stopped: p1" in ended.error.message
    for left in ("run_paused", "run_kept"):  # waiting for a person; held by a live holder
        record = await runs.get(left)
        assert record is not None and record.status is not RunStatus.ERROR
    with pytest.raises(LeaseLostError):
        await runs.heartbeat("run_held", "p1")


async def test_an_answered_run_held_when_it_paused_is_held_again_or_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As agent-runs: answered, a run held when it paused is whoever continues it's to hold —
    another holder may — and one nobody holds within the grace ends ``ERROR``; a run never
    held is left as it is."""
    runs = LocalRuns()
    for run_id in ("run_gone", "run_taken", "run_never"):
        await runs.start(start(run_id))
        if run_id != "run_never":
            await runs.heartbeat(run_id, "p1", lease_seconds=60)
        await runs.pause(interrupt(run_id))
    await runs.resume(resolution("run_taken"))
    await runs.heartbeat("run_taken", "p2", lease_seconds=60)  # another server continues it
    await runs.resume(resolution("run_never"))
    monkeypatch.setattr(local_runs, "RESUME_GRACE_SECONDS", -1.0)  # the grace already passed
    await runs.resume(resolution("run_gone"))
    assert await runs.claim("w", ["a"]) is None
    gone = await runs.get("run_gone")
    assert gone is not None and gone.status is RunStatus.ERROR and gone.error is not None
    assert gone.error.code == "holder_lost"
    assert "nobody took the run up after its answer" in gone.error.message
    for kept in ("run_taken", "run_never"):
        record = await runs.get(kept)
        assert record is not None and record.status is RunStatus.RUNNING


async def test_its_holder_lets_go_of_a_held_run_which_goes_on_unheld() -> None:
    runs = LocalRuns()
    await runs.start(start())
    await runs.heartbeat("run_1", "p1", lease_seconds=-1)
    with pytest.raises(LeaseLostError):
        await runs.release("run_1", "p2")
    released = await runs.release("run_1", "p1", checkpoint={"calls": {}})
    assert released.status is RunStatus.RUNNING and released.checkpoint == {"calls": {}}
    assert await runs.claim("w", ["a"]) is None  # its hold lapsed before: none now
    record = await runs.get("run_1")
    assert record is not None and record.status is RunStatus.RUNNING
    with pytest.raises(LeaseLostError):
        await runs.release("run_1", "p1")


async def test_a_claim_for_a_tenant_takes_only_that_tenants_runs() -> None:
    runs = LocalRuns()
    await runs.start(start("run_other", tenant="other"), queue=True)
    assert await runs.claim("w", ["a"], tenant="t") is None
    claimed = await runs.claim("w", ["a"], tenant="other")
    assert claimed is not None and claimed.run.tenant_id == "other"


async def test_a_resumed_durable_run_goes_back_to_the_queue() -> None:
    runs = LocalRuns()
    await runs.start(start(), queue=True)
    await runs.claim("w", ["a"])
    await runs.pause(interrupt())
    assert (await runs.resume(resolution())).status is RunStatus.QUEUED
    claimed = await runs.claim("w", ["a"])
    assert claimed is not None and claimed.run.last_resolution is not None


async def test_a_cancel_ends_a_paused_run_and_a_lapsed_worker_cannot_write() -> None:
    runs = LocalRuns()
    await runs.start(start())
    await runs.pause(interrupt())
    cancel = resolution().model_copy(update={"decision": InterruptDecision.CANCEL})
    assert (await runs.resume(cancel)).status is RunStatus.CANCELLED
    await runs.start(start("run_2"), queue=True)
    await runs.claim("w1", ["a"])
    with pytest.raises(LeaseLostError):
        await runs.finish("run_2", RunStatus.SUCCESS, worker_id="w2")
    assert (await runs.finish("run_2", RunStatus.SUCCESS, worker_id="w1")).final


async def test_another_tenants_run_is_not_there() -> None:
    runs = LocalRuns()
    await runs.start(start())
    await runs.pause(interrupt())
    assert await runs.get("run_1", tenant="other") is None
    assert await runs.get("run_1", tenant="t") is not None
    assert await runs.get("run_1") is not None  # no tenant named: every tenant's
    with pytest.raises(NotFoundError) as missing:
        await runs.resume(resolution(), tenant="other")
    assert (missing.value.code, missing.value.status) == ("NOT_FOUND", 404)
    with pytest.raises(NotFoundError):
        await runs.finish("run_1", RunStatus.CANCELLED, tenant="other")
    assert [s async for s in runs.iterate(tenant="other")] == []


async def test_listing_filters_and_stops_after_its_pages() -> None:
    runs = LocalRuns()
    for n in range(5):
        await runs.start(start(f"run_{n}", agent="a" if n % 2 else "b"))
    await runs.finish("run_4", RunStatus.SUCCESS)
    newest_first = [s.run_id async for s in runs.iterate()]
    assert newest_first == ["run_4", "run_3", "run_2", "run_1", "run_0"]
    assert [s.run_id async for s in runs.iterate(agent_id="a")] == ["run_3", "run_1"]
    assert [s.run_id async for s in runs.iterate(status=RunStatus.SUCCESS)] == ["run_4"]
    assert [s.run_id async for s in runs.iterate(thread_id="run_2")] == []  # no thread given
    assert [s.run_id async for s in runs.iterate(parent_run_id="run_0")] == []
    assert len([s async for s in runs.iterate(limit=2, max_pages=2)]) == 4


async def test_listing_keeps_one_users_runs_and_only_top_level_ones_as_agent_runs_does() -> None:
    """``user``: a run whose ``user_id`` is that user, or with none (a schedule's run) whose
    ``on_behalf_of`` is (agent-runs' ``RUN_USER``); ``top_level``: no run another run started."""
    runs = LocalRuns()
    made = {
        "own": {"user_id": "ada"},
        "scheduled": {"user_id": None, "on_behalf_of": "ada"},
        "for_bob": {"user_id": "bob", "on_behalf_of": "ada"},
        "child": {"user_id": "ada", "parent_run_id": "own"},
        "bobs": {"user_id": "bob"},
    }
    for run_id, fields in made.items():
        await runs.start(start(run_id).model_copy(update=fields))
    assert {s.run_id async for s in runs.iterate(user="ada")} == {"child", "scheduled", "own"}
    tops = {s.run_id async for s in runs.iterate(user="ada", top_level=True)}
    assert tops == {"scheduled", "own"}
    assert len([s async for s in runs.iterate(top_level=True)]) == 4


async def test_listing_is_newest_started_first_as_the_runs_service_lists() -> None:
    """By ``created_at``, then ``run_id``, both descending (agent-runs' ``_listing``): a run
    changed later is not listed earlier for it."""
    runs = LocalRuns()
    for run_id in ("run_a", "run_b", "run_c", "run_d"):
        await runs.start(start(run_id))
    await runs.finish("run_a", RunStatus.SUCCESS)  # started first, changed last
    at = runs._runs["run_c"].created_at
    runs._runs["run_d"] = runs._runs["run_d"].model_copy(update={"created_at": at})
    assert [s.run_id async for s in runs.iterate()] == ["run_d", "run_c", "run_b", "run_a"]


async def test_a_parents_children_are_listed_from_its_own_index_and_leave_it_when_forgotten() -> (
    None
):
    """``iterate(parent_run_id=)`` reads the parent's children only (a run's ending asks it
    every time: it must not scan every run kept), and a child the store forgets leaves it."""
    runs = LocalRuns(keep_finished=1)
    await runs.start(start("parent"))
    for child in ("kid_1", "kid_2"):
        await runs.start(start(child).model_copy(update={"parent_run_id": "parent"}))
    await runs.start(start("other"))
    listed = {s.run_id async for s in runs.iterate(parent_run_id="parent")}
    assert listed == {"kid_1", "kid_2"}
    await runs.finish("kid_1", RunStatus.SUCCESS, output="ok")
    await runs.finish("kid_2", RunStatus.SUCCESS, output="ok")  # kid_1 is forgotten: cap 1
    assert [s.run_id async for s in runs.iterate(parent_run_id="parent")] == ["kid_2"]
    await runs.finish("other", RunStatus.SUCCESS, output="ok")  # and now kid_2
    assert [s.run_id async for s in runs.iterate(parent_run_id="parent")] == []
    assert runs._children == {}


async def test_a_due_schedule_queues_a_run_when_a_worker_claims() -> None:
    runs = LocalRuns()
    schedule = await runs.schedules.create(
        ScheduleSpec(
            tenant_id="t",
            agent_id="a",
            name="daily",
            cadence="0 6 * * *",
            timezone="Europe/Paris",
            on_behalf_of="u",
            input="report",
        )
    )
    assert schedule.next_fire_at is not None and schedule.next_fire_at > datetime.now(UTC)
    assert await runs.claim("w", ["a"]) is None
    runs._schedules[schedule.schedule_id] = schedule.model_copy(
        update={"next_fire_at": datetime.now(UTC) - timedelta(seconds=1)}
    )
    fired = await runs.claim("w", ["a"])
    assert fired is not None and fired.run.input == "report"
    assert fired.run.metadata["schedule_id"] == schedule.schedule_id


async def test_a_fired_run_is_the_one_the_contracts_build_for_the_schedule() -> None:
    """``Schedule.run_start``'s run, as agent-runs queues it: nobody is present at a fire
    (``user_id`` is ``None``) and the run acts for ``on_behalf_of``, which is its user to the
    harness (``Identity.of``); it carries the fire's key and the fire's own metadata."""
    runs = LocalRuns()
    spec = ScheduleSpec(
        tenant_id="t",
        agent_id="a",
        name="daily",
        cadence="manual",
        on_behalf_of="u",
        input="report",
        priority=3,
        concurrency_key="k",
        metadata={"thread_id": "c-1", "schedule_id": "not this one"},
    )
    schedule = await runs.schedules.create(spec)
    tick = datetime(2026, 1, 2, 9, tzinfo=timezone(timedelta(hours=2)))
    fired = await runs.schedules.fire(schedule.schedule_id, at=tick)
    record = await runs.get(fired.run_id)
    assert record is not None
    built = schedule.run_start(fire_time=tick, thread_id="c-1", run_id=record.run_id)
    assert RunStart.model_validate(record.model_dump(include=set(RunStart.model_fields))) == built
    assert (record.user_id, record.on_behalf_of, record.thread_id) == (None, "u", "c-1")
    assert Identity.of(record).user == "u"
    assert (record.priority, record.concurrency_key) == (3, "k")
    assert record.idempotency_key == fired.idempotency_key
    assert record.idempotency_key == f"{schedule.schedule_id}@2026-01-02T07:00:00+00:00"
    assert record.metadata == {
        "thread_id": "c-1",
        "schedule_id": schedule.schedule_id,
        "schedule_name": "daily",
        "fire_time": "2026-01-02T07:00:00+00:00",
        "created_by": schedule.created_by,
    }


@pytest.mark.parametrize("was", list(RunStatus))
@pytest.mark.parametrize("to", list(RunStatus))
async def test_a_move_is_the_contracts_own(was: RunStatus, to: RunStatus) -> None:
    """The store moves a run as ``RunRecord.moved`` does, and so as agent-runs does: the same
    moves refused (a status never becomes itself), as the store's own ``ConflictError``, and
    the same clearing of what the run waited on and of its checkpoint."""
    runs = LocalRuns()
    begun = RunRecord.from_start(start())
    waiting = {"awaiting": interrupt()} if was is RunStatus.PAUSED else {}
    record = begun.model_copy(update={"status": was, "checkpoint": {"k": 1}, **waiting})
    runs._runs[record.run_id] = record
    changes = {"awaiting": interrupt()} if to is RunStatus.PAUSED else {}
    for keep in (False, True):
        try:
            wanted = record.moved(to, keep_checkpoint=keep, **changes)
        except ValueError:
            with pytest.raises(ConflictError, match=f"cannot become {to.value}") as refused:
                runs._move(record, to, keep_checkpoint=keep, **changes)
            assert (refused.value.code, refused.value.status) == ("CONFLICT", 409)
            assert runs._runs[record.run_id] is record
            continue
        moved = runs._move(record, to, keep_checkpoint=keep, **changes)
        assert moved.model_dump(exclude={"updated_at", "worked_seconds"}) == wanted.model_dump(
            exclude={"updated_at", "worked_seconds"}
        )


async def test_a_repeated_ending_is_refused_and_changes_nothing() -> None:
    runs = LocalRuns()
    await runs.start(start())
    done = await runs.finish("run_1", RunStatus.SUCCESS, output="ok")
    with pytest.raises(ConflictError, match="a SUCCESS run cannot become SUCCESS"):
        await runs.finish("run_1", RunStatus.SUCCESS, output="other")
    assert await runs.get("run_1") == done


async def test_a_record_the_contract_refuses_is_not_a_conflict() -> None:
    """A move the status allows whose record is refused (an error on a run that did not
    fail) is the contract's ``ValidationError``, not a conflict to read away."""
    runs = LocalRuns()
    await runs.start(start())
    failed = AgentError(code="x", category=ErrorCategory.TOOL, message="m", retryable=False)
    with pytest.raises(ValidationError) as refused:
        await runs.finish("run_1", RunStatus.SUCCESS, error=failed)
    assert not isinstance(refused.value, ConflictError)
    assert (await runs.get("run_1")).status is RunStatus.RUNNING  # type: ignore[union-attr]


async def test_a_saved_checkpoint_moves_nothing() -> None:
    """A heartbeat's checkpoint is kept on the run as it is: no move, its status and its
    working time as they were."""
    runs = LocalRuns()
    await runs.start(start(), queue=True)
    claimed = await runs.claim("w", ["a"])
    assert claimed is not None
    await runs.heartbeat("run_1", "w", checkpoint={"k": 1})
    kept = await runs.get("run_1")
    assert kept is not None and kept.status is RunStatus.RUNNING
    assert kept.checkpoint == {"k": 1} and kept.updated_at >= claimed.run.updated_at
    assert kept.worked_seconds == 0 and "run_1" in runs._running_since


async def test_local_schedules_upsert_on_agent_person_cadence_and_input() -> None:
    runs = LocalRuns()

    def spec(**changes: object) -> ScheduleSpec:
        fields = {"tenant_id": "t", "agent_id": "a", "name": "n", "cadence": "daily"}
        return ScheduleSpec(**{**fields, "on_behalf_of": "u", "input": {"x": 1}, **changes})

    first = await runs.schedules.create(spec())
    assert (await runs.schedules.create(spec(name="renamed"))).schedule_id == first.schedule_id
    assert (await runs.schedules.create(spec(input={"x": 2}))).schedule_id != first.schedule_id
    assert (await runs.schedules.create(spec(on_behalf_of="v"))).schedule_id != first.schedule_id


async def test_local_artifacts_are_kept_per_tenant() -> None:
    runs = LocalRuns()
    await runs.start(start())
    ref = await runs.artifacts.upload("run_1", b'{"a":1}', tenant="t")
    assert ref.size_bytes == 7 and ref.mime_type == "application/json"
    assert ref.checksum is not None and ref.checksum.startswith("sha256:")
    assert await runs.artifacts.download(ref.artifact_id, tenant="t") == b'{"a":1}'
    assert await runs.artifacts.download(ref.artifact_id) == b'{"a":1}'
    assert await runs.artifacts.download(ref.artifact_id, tenant="other") is None
    assert await runs.artifacts.download("art_missing", tenant="t") is None
    csv = await runs.artifacts.upload("run_1", b"a,b", mime_type="text/csv")
    assert csv.mime_type == "text/csv"
    with pytest.raises(NotFoundError):
        await runs.artifacts.upload("run_1", b"x", tenant="other")


async def test_a_failed_finish_carries_its_error() -> None:
    runs = LocalRuns()
    await runs.start(start())
    error = AgentError(code="Boom", message="it broke")
    failed = await runs.finish("run_1", RunStatus.ERROR, error=error, tenant="t")
    assert failed.error == error
    await runs.aclose()


async def test_a_resume_of_a_run_the_store_never_had_is_refused() -> None:
    with pytest.raises(NotFoundError, match="no run run_1"):
        await LocalRuns().resume(resolution())


async def test_a_manual_schedule_never_fires_on_its_own() -> None:
    runs = LocalRuns()
    manual = await runs.schedules.create(
        ScheduleSpec(tenant_id="t", agent_id="a", name="m", cadence="manual", on_behalf_of="u")
    )
    assert manual.next_fire_at is None
    assert await runs.claim("w", ["a"]) is None


async def test_a_schedule_is_fired_on_demand_as_agent_runs_fires_it() -> None:
    runs = LocalRuns()
    manual = await runs.schedules.create(
        ScheduleSpec(
            tenant_id="t", agent_id="a", name="m", cadence="manual", on_behalf_of="u", input="go"
        )
    )
    fired = await runs.schedules.fire(manual.schedule_id, tenant="t")  # a manual one: now
    assert fired.schedule.last_run_id == fired.run_id and fired.schedule.next_fire_at is None
    assert fired.idempotency_key.startswith(f"{manual.schedule_id}@")
    claimed = await runs.claim("w", ["a"])
    assert claimed is not None and claimed.run.run_id == fired.run_id
    tick = datetime(2026, 10, 6, 6, tzinfo=UTC)
    first = await runs.schedules.fire(manual.schedule_id, at=tick)
    again = await runs.schedules.fire(manual.schedule_id, at=tick)  # the same tick: the same run
    assert again.run_id == first.run_id != fired.run_id and again.fire_time == tick
    daily = await runs.schedules.create(
        ScheduleSpec(tenant_id="t", agent_id="a", name="d", cadence="daily", on_behalf_of="u")
    )
    due = datetime.now(UTC) - timedelta(seconds=1)
    runs._schedules[daily.schedule_id] = daily.model_copy(update={"next_fire_at": due})
    assert (await runs.schedules.fire(daily.schedule_id)).fire_time == due  # the tick it is due for
    with pytest.raises(NotFoundError, match="no schedule"):
        await runs.schedules.fire(manual.schedule_id, tenant="other")
    with pytest.raises(NotFoundError, match="no schedule"):
        await runs.schedules.fire("sch_missing")


async def test_a_runs_working_time_grows_each_time_it_stops_running() -> None:
    runs = LocalRuns()
    await runs.start(start())
    await asyncio.sleep(0.02)
    paused = await runs.pause(interrupt())
    assert paused.worked_seconds >= 0.02
    await asyncio.sleep(0.05)  # waiting for a person does not count
    await runs.resume(resolution(), tenant="t")
    await asyncio.sleep(0.02)
    done = await runs.finish("run_1", RunStatus.SUCCESS, tenant="t")
    assert 0.04 <= done.worked_seconds < paused.worked_seconds + 0.05


async def test_a_cancel_stops_a_held_run_through_its_worker() -> None:
    runs = LocalRuns()
    await runs.start(start(), queue=True)
    claimed = await runs.claim("w", ["a"], lease_seconds=30)
    assert claimed is not None and not claimed.lease.cancel_requested
    asked = await runs.cancel("run_1", reason="dup", tenant="t")
    assert asked.status is RunStatus.RUNNING  # its worker stops it
    assert (await runs.cancel("run_1", reason="dup")).status is RunStatus.RUNNING  # a retry
    lease = await runs.heartbeat("run_1", "w", lease_seconds=300, checkpoint={"calls": {}})
    assert lease.cancel_requested and lease.expires_at == claimed.lease.expires_at  # not extended
    released = await runs.release("run_1", "w", checkpoint={"calls": {"k": [1]}})
    assert released.status is RunStatus.CANCELLED  # released after the cancel: it ends
    with pytest.raises(ConflictError, match="already ended CANCELLED"):
        await runs.cancel("run_1")

    await runs.start(start("run_2"), queue=True)
    await runs.claim("w", ["a"], lease_seconds=-1)  # its worker dies
    await runs.cancel("run_2")
    assert await runs.claim("w2", ["a"]) is None  # the lapsed lease cancels it, not a retry
    lapsed = await runs.get("run_2")
    assert lapsed is not None and lapsed.status is RunStatus.CANCELLED


async def test_a_released_run_goes_back_on_the_queue_with_its_progress() -> None:
    runs = LocalRuns()
    timed = start().model_copy(update={"timeout_seconds": 60})
    await runs.start(timed, queue=True)
    claimed = await runs.claim("w", ["a"])
    assert claimed is not None and claimed.lease.remaining_seconds == 60
    released = await runs.release("run_1", "w", checkpoint={"calls": {"k": [1]}}, tenant="t")
    assert released.status is RunStatus.QUEUED and released.attempt == 2
    again = await runs.claim("w2", ["a"])
    assert again is not None and again.run.checkpoint == {"calls": {"k": [1]}}
    assert again.lease.remaining_seconds is not None and again.lease.remaining_seconds < 60
    await runs.release("run_1", "w2")  # no progress to save: the one there is kept
    kept = await runs.get("run_1")
    assert kept is not None and kept.checkpoint == {"calls": {"k": [1]}}


# --------------------------------------------------------------------------- retention
async def finished(runs: LocalRuns, run_id: str) -> None:
    await runs.start(start(run_id))
    await runs.finish(run_id, RunStatus.SUCCESS, output="ok")


async def test_finished_runs_are_kept_up_to_the_cap_and_others_always() -> None:
    """An in-process store never grows without bound (I9): the most recently finished runs
    are kept, up to ``keep_finished``; paused, queued and running ones always."""
    runs = LocalRuns(keep_finished=3)
    await runs.start(start("run_paused"))
    await runs.pause(interrupt("run_paused"))
    await runs.start(start("run_running"))
    await runs.start(start("run_queued"), queue=True)
    for n in range(1000):
        await finished(runs, f"run_{n}")
    assert len(runs._runs) == 6 and len(runs._finished) == 3
    assert await runs.get("run_0") is None and await runs.get("run_999") is not None
    for kept in ("run_paused", "run_running", "run_queued"):
        assert await runs.get(kept) is not None
    assert runs._queued == {"run_queued"} and list(runs._queue) == ["run_queued"]


async def test_finished_runs_go_after_their_time_with_their_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("trellis.harness.runs.time.monotonic", lambda: clock[0])
    runs = LocalRuns(keep_finished_seconds=60)
    await runs.start(start("run_a"))
    shared = await runs.artifacts.upload("run_a", b"same", tenant="t")
    own = await runs.artifacts.upload("run_a", b"mine", tenant="t")
    await runs.finish("run_a", RunStatus.SUCCESS)
    await runs.start(start("run_b"))
    await runs.artifacts.upload("run_b", b"same", tenant="t")
    clock[0] += 61
    await runs.finish("run_b", RunStatus.ERROR)  # a finish forgets what is past its time
    assert await runs.get("run_a") is None and await runs.get("run_b") is not None
    assert await runs.artifacts.download(own.artifact_id) is None
    assert await runs.artifacts.download(shared.artifact_id) == b"same"  # still run_b's
    clock[0] += 61
    await finished(runs, "run_c")
    assert await runs.artifacts.download(shared.artifact_id) is None
    assert runs._artifact_runs == {} and set(runs._run_artifacts) == set()


async def test_a_schedules_listing_pages_by_offset_and_ends_on_its_last_page() -> None:
    runs = LocalRuns()
    for n in range(4):
        await runs.schedules.create(
            ScheduleSpec(
                tenant_id="t", agent_id="a", name=f"s{n}", cadence="daily", on_behalf_of=f"u{n}"
            )
        )
    first = await runs.schedules.list(limit=2, tenant="t")
    assert [s.name for s in first.items] == ["s3", "s2"] and first.next_cursor == "2"
    last = await runs.schedules.list(limit=2, cursor=first.next_cursor, tenant="t")
    assert [s.name for s in last.items] == ["s1", "s0"] and last.next_cursor is None
    assert (await runs.schedules.list(limit=4, tenant="t")).next_cursor is None


async def test_by_default_1000_finished_runs_are_kept_for_an_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("trellis.harness.runs.time.monotonic", lambda: clock[0])
    runs = LocalRuns()
    for n in range(1001):
        await finished(runs, f"run_{n}")
    assert await runs.get("run_0") is None and await runs.get("run_1") is not None
    clock[0] += 3599
    await finished(runs, "run_late")  # the 1,000 most recent: run_1 goes
    assert await runs.get("run_1") is None and await runs.get("run_2") is not None  # in the hour
    clock[0] += 2
    await finished(runs, "run_later")
    assert await runs.get("run_3") is None and await runs.get("run_late") is not None  # past it


async def test_a_forgotten_scheduled_run_takes_its_tick_along() -> None:
    runs = LocalRuns(keep_finished=0)
    schedule = await runs.schedules.create(
        ScheduleSpec(tenant_id="t", agent_id="a", name="n", cadence="daily", on_behalf_of="u")
    )
    runs._schedules[schedule.schedule_id] = schedule.model_copy(
        update={"next_fire_at": datetime.now(UTC) - timedelta(seconds=1)}
    )
    fired = await runs.claim("w", ["a"])
    assert fired is not None and len(runs._fired) == 1
    await runs.finish(fired.run.run_id, RunStatus.SUCCESS, worker_id="w")
    assert runs._fired == {} and runs._fired_by_run == {} and runs._runs == {}


async def test_a_cancelled_queued_run_leaves_the_queue_when_it_is_forgotten() -> None:
    runs = LocalRuns(keep_finished=0)
    await runs.start(start("run_q"), queue=True)
    await runs.cancel("run_q", reason="no")
    assert list(runs._queue) == [] and runs._runs == {}


def test_retention_is_a_number_from_0() -> None:
    from trellis.contracts import ConfigurationError

    with pytest.raises(ConfigurationError, match="from 0"):
        LocalRuns(keep_finished=-1)


def kept_under(folder: Path, named: str) -> list[bytes]:
    """What the files hold under the one folder of ``folder`` named ``named``."""
    [found] = folder.glob(named)
    return [kept.read_bytes() for kept in sorted(found.rglob("*")) if kept.is_file()]


def made(folder: Path) -> list[Path]:
    """The folders stores made for their payloads under ``folder``."""
    return list(folder.glob("trellis-runs-*"))


async def test_the_folder_a_store_made_for_its_payloads_goes_with_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store given no ``payload_root`` keeps its payload objects (a checkpoint's segments)
    in a temporary folder it makes (``trellis-runs-*``): closing the store removes the folder
    and what the runs wrote in it ("nothing survives a restart" holds on the disk too), and
    a second close changes nothing."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    runs = LocalRuns()
    await runs.start(start())
    await runs.artifacts.put_payload("run_1", b"a checkpoint's segment", tenant="t")
    assert kept_under(tmp_path, "trellis-runs-*") == [b"a checkpoint's segment"]
    await runs.aclose()
    assert made(tmp_path) == []
    await runs.aclose()


async def test_the_store_a_harness_makes_for_itself_goes_with_the_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no agent-runs (memory off: no ``RUNS_URL``) the harness makes its own store
    (``LocalRuns``) and closes it with itself: no payload folder is left on the disk."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    async with Harness(config=Settings(), memory=False) as h:
        assert isinstance(h.runs, LocalRuns) and len(made(tmp_path)) == 1
    assert made(tmp_path) == []


async def test_the_folder_of_a_store_never_closed_goes_when_the_store_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store nobody closes (one its caller gave a harness, and never closed) takes its
    folder with it when it is collected — or, at the latest, when the process exits — as
    ``tempfile.TemporaryDirectory`` does."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    runs = LocalRuns()
    await runs.start(start())
    await runs.artifacts.put_payload("run_1", b"a checkpoint's segment", tenant="t")
    [folder] = made(tmp_path)
    del runs
    gc.collect()
    assert not folder.exists()


async def test_a_folder_the_caller_gave_the_store_is_left_alone(tmp_path: Path) -> None:
    """``payload_root`` is the caller's: neither closing the store nor its end removes it or
    what the runs wrote in it."""
    given = tmp_path / "payloads"
    given.mkdir()
    runs = LocalRuns(payload_root=given)
    await runs.start(start())
    await runs.artifacts.put_payload("run_1", b"a checkpoint's segment", tenant="t")
    await runs.aclose()
    del runs
    gc.collect()
    kept = [f.read_bytes() for f in sorted(given.rglob("*")) if f.is_file()]
    assert kept == [b"a checkpoint's segment"]


# --------------------------------------------------------------------------- several statuses
#: the children a run's end lists, as agent-runs answers ``GET /v1/runs`` (newest first)
LISTED = [
    {
        "run_id": "run_paused",
        "agent_id": "a",
        "status": "PAUSED",
        "updated_at": "2026-12-01T00:00:02Z",
    },
    {
        "run_id": "run_running",
        "agent_id": "a",
        "status": "RUNNING",
        "updated_at": "2026-12-01T00:00:01Z",
    },
]


def _agent_runs(asked: list[str | None], *, several: bool) -> Any:
    """An agent-runs answering ``GET /v1/runs`` with :data:`LISTED` in the statuses asked:
    ``several``, one that lists several at once (``status=A,B``); else one older than that,
    which reads ``A,B`` as one status it does not know and refuses it (422), as FastAPI does."""
    import httpx

    from trellis.runs import RunsClient

    def handle(request: httpx.Request) -> httpx.Response:
        status = request.url.params.get("status")
        asked.append(status)
        if status and "," in status and not several:
            error = {"loc": ["query", "status"], "msg": "Input should be ...", "type": "enum"}
            problem = {
                "type": "urn:trellis:problem:validation",
                "title": "Invalid request",
                "status": 422,
                "detail": "the request is invalid",
                "code": "VALIDATION",
                "retryable": False,
                "details": {"errors": [error]},
            }
            return httpx.Response(422, json=problem)
        wanted = status.split(",") if status else None
        rows = [r for r in LISTED if wanted is None or r["status"] in wanted]
        return httpx.Response(200, json=rows)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://runs.test")
    return RunsClient("http://runs.test", api_key="key", http_client=client, max_retries=0)


async def test_several_statuses_are_one_request_to_an_agent_runs_that_lists_them() -> None:
    """``of_statuses`` asks agent-runs once for several statuses (``status=PAUSED,RUNNING``);
    one status is the request it always was."""
    from trellis.harness.runs import lists_several, of_statuses

    asked: list[str | None] = []
    runs = _agent_runs(asked, several=True)
    both = (RunStatus.RUNNING, RunStatus.PAUSED)
    found = [s.run_id async for s in of_statuses(runs, both, parent_run_id="p")]
    assert found == ["run_paused", "run_running"] and asked == ["PAUSED,RUNNING"]
    assert lists_several(runs)
    asked.clear()
    found = [s.run_id async for s in of_statuses(runs, (RunStatus.RUNNING,), parent_run_id="p")]
    assert found == ["run_running"] and asked == ["RUNNING"]
    await runs.aclose()


async def test_an_agent_runs_older_than_several_statuses_is_listed_one_status_at_a_time() -> None:
    """An agent-runs that lists one status at a time refuses several (never a listing of
    fewer than asked): the harness lists each on its own, every run found, and asks it for
    several no more (found out once a client)."""
    from trellis.harness.runs import lists_several, of_statuses

    asked: list[str | None] = []
    runs = _agent_runs(asked, several=False)
    both = (RunStatus.RUNNING, RunStatus.PAUSED)
    found = [s.run_id async for s in of_statuses(runs, both, parent_run_id="p")]
    assert sorted(found) == ["run_paused", "run_running"]
    assert asked == ["PAUSED,RUNNING", "RUNNING", "PAUSED"]
    assert not lists_several(runs)
    asked.clear()
    found = [s.run_id async for s in of_statuses(runs, both, parent_run_id="p")]
    assert sorted(found) == ["run_paused", "run_running"] and asked == ["RUNNING", "PAUSED"]
    await runs.aclose()


async def test_a_store_without_several_statuses_or_an_older_client_is_listed_one_at_a_time() -> (
    None
):
    """A store that says nothing of several statuses (another store, a trellis-runs older
    than them) is never asked for several; another failure of a listing of several is raised
    as it came, not taken for an older agent-runs."""
    from trellis.harness.runs import of_statuses

    asked: list[Any] = []

    class Plain:
        async def iterate(self, **given: Any) -> Any:
            asked.append(given["status"])
            if False:  # an async generator listing nothing
                yield

    both = (RunStatus.RUNNING, RunStatus.PAUSED)
    assert [s async for s in of_statuses(cast("Any", Plain()), both)] == []
    assert asked == list(both)

    class Down(LocalRuns):
        def iterate(self, **given: Any) -> Any:
            raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        [s async for s in of_statuses(Down(), both)]
    with pytest.raises(ValueError, match="at least one status"):  # never a listing of any
        [s async for s in LocalRuns().iterate(status=())]
