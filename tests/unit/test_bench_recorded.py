"""A round's recorded runs read back and scored again offline (``benchmark/cost/recorded.py``):
a scripted run's turns scored again from its files alone give the scores it recorded, a
``schedules`` chat kept in its row is checked again as it was, and every recording that cannot
be read back is refused with its file and line."""

from __future__ import annotations

import argparse
import gzip
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import recorded, run
from benchmark.cost import schedules as sched
from trellis import Settings
from trellis.contracts import Schedule, ScheduleSpec
from trellis.harness.schedules import TASK

#: A file the run keeps (cando-05), another chat (cando-05 t1, explain-07 t1), a turn sent
#: while the one before works (advconv-12), a failed call (edge-03) and an abstain (nodata-04).
PICK = "multihop-01,explain-07,cando-05,advconv-12,edge-03,nodata-04"


def _args(out: Path, **kw: Any) -> argparse.Namespace:
    base = cx.arguments(["--scripted", "--out", str(out)])
    for k, v in kw.items():
        setattr(base, k, v)
    return base


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run.Settings, "from_env", classmethod(lambda cls: Settings()))


@pytest.fixture(scope="module")
def scripted_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A scripted run of :data:`PICK` (its rows' file): run once for the module."""
    import asyncio

    out = tmp_path_factory.mktemp("round") / "cx"
    patched = pytest.MonkeyPatch()
    patched.setattr(run.Settings, "from_env", classmethod(lambda cls: Settings()))
    try:
        # no code: the scripted model keeps its file with the query (``save_as``), read back
        asyncio.run(
            cx.bench(
                _args(out, cases=PICK, adapter="react", variant="main-nocode"),
                progress=lambda _: None,
            )
        )
    finally:
        patched.undo()
    return out.with_suffix(".jsonl")


def test_every_turn_scored_again_from_the_run_files_alone_scores_as_recorded(
    scripted_run: Path,
) -> None:
    found = list(recorded.rescored(scripted_run.parent))
    assert {x.row["case"] for x in found} == set(PICK.split(","))
    for x in found:
        kept = next(t for t in x.row["turns"] if t["turn"] == x.turn)
        assert x.detail == kept["score"], (x.row["case"], x.turn)
    by = {(x.row["case"], x.turn): x for x in found}
    file_turn = next(t for x in found if x.row["case"] == "cando-05" for t in x.row["turns"])
    assert file_turn["kept"], "the kept file's bytes are in the row"
    assert ("explain-07", 1) in by and ("advconv-12", 1) in by
    report = json.loads(scripted_run.with_suffix(".json").read_text())
    assert report["world_seed"] == 2026 and "sha" in report


def test_the_rescore_command_prints_each_arms_passes_and_no_change(
    scripted_run: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert recorded.main(["rescore", str(scripted_run.parent)]) == 0
    said = capsys.readouterr().out
    assert "0 of" in said and "scores changed" in said and "react-main-nocode" in said


def test_requests_gzipped_are_read_as_written(scripted_run: Path, tmp_path: Path) -> None:
    stem = tmp_path / "cx"
    for suffix in (".jsonl", ".json"):
        stem.with_suffix(suffix).write_bytes(scripted_run.with_suffix(suffix).read_bytes())
    plain = Path(f"{scripted_run.with_suffix('')}.requests.jsonl").read_bytes()
    Path(f"{stem}.requests.jsonl.gz").write_bytes(gzip.compress(plain))
    assert all(not x.flipped for x in recorded.rescored(tmp_path))


# --------------------------------------------------------------------------- schedules
NOW = datetime(2026, 11, 3, 8, 30, tzinfo=UTC)


def _made(cron: str) -> Schedule:
    spec = ScheduleSpec(
        tenant_id="t", agent_id="a", name="x", cadence=cron, timezone="Asia/Kolkata",
        on_behalf_of="u", metadata={TASK: {"task": "sales summary", "condition": None,
                                           "once": False}},
    )  # fmt: skip
    return Schedule.from_spec(spec).model_copy(update={"schedule_id": "s1"})


def test_a_schedules_chat_kept_in_its_row_is_the_chat_its_check_read() -> None:
    chat = sched.Chat(
        now=NOW, zone="Asia/Kolkata", answers=["Done: every day at 9am."],
        asked=[None], calls=[[("schedule_task", {"cron": "0 9 * * *"}, "made s1")]],
        after=[_made("0 9 * * *")], min_interval=60.0, max_per_user=20,
    )  # fmt: skip
    again = sched.Chat.of(json.loads(json.dumps(chat.record())))
    assert again == chat
    check = sched.scheduled("0 9 * * *")
    assert check(again) == check(chat) == []


def _schedules_run(folder: Path, row: dict[str, Any]) -> Path:
    rows = folder / "sched.jsonl"
    rows.write_text(json.dumps(row) + "\n")
    rows.with_suffix(".json").write_text(json.dumps({"suite": "schedules"}))
    return rows


def test_a_schedules_case_is_checked_again_from_its_row(tmp_path: Path) -> None:
    case = next(c for c in sched.cases() if c.id == "daily-9")
    chat = sched.Chat(now=NOW, zone=case.zone, answers=["Done."], asked=[None], calls=[[]])
    rows = _schedules_run(tmp_path, {"case": "daily-9", "passed": True, "chat": chat.record()})
    (found,) = recorded.rescored(rows)
    assert found.recorded is True and found.now is False and found.flipped
    assert found.detail["problems"] == case.check(chat)


# --------------------------------------------------------------------------- refused
def _complex_run(folder: Path, rows: str, requests: str | None = None) -> Path:
    path = folder / "cx.jsonl"
    path.write_text(rows)
    path.with_suffix(".json").write_text(json.dumps({"suite": "complex"}))
    if requests is not None:
        (folder / "cx.requests.jsonl").write_text(requests)
    return path


ROW = {"case": "nodata-04", "history": "thread", "adapter": "react", "turns": []}


@pytest.mark.parametrize(
    ("rows", "line", "why"),
    [
        ('{"case": "nodata-04", "history": "thread", "turns": []}\n{"case": \n', 2, "not JSON"),
        ('{"case": "nodata-04", "turns": []}\n', 1, "malformed: KeyError\\('history'\\)"),
        ("[1, 2]\n", 1, "a list, not a JSON object"),
        ('{"turns": []}\n', 1, "a row with no case or no turns"),
        ('{"case": "no-such-case", "history": "thread", "turns": []}\n', 1, "not in this checkout"),
        ('{"case": "nodata-04", "history": "thread", "turns": [{"turn": 0}]}\n', 1, "lacks"),
    ],
)
def test_a_row_that_cannot_be_read_is_refused_with_its_file_and_line(
    tmp_path: Path, rows: str, line: int, why: str
) -> None:
    path = _complex_run(tmp_path, rows)
    with pytest.raises(recorded.RecordingError, match=why) as caught:
        list(recorded.rescored(tmp_path))
    assert (caught.value.path, caught.value.line) == (path, line)
    assert str(caught.value).startswith(f"{path}:{line}: ")


def test_a_row_recorded_before_the_runs_kept_their_inputs_is_refused(tmp_path: Path) -> None:
    turn = {"turn": 0, "thread": "a", "answer": "14", "score": {"correct": False}}
    _complex_run(tmp_path, json.dumps(ROW | {"turns": [turn]}) + "\n")
    with pytest.raises(recorded.RecordingError, match=r"lacks \['told', 'kept', 'scored_with'\]"):
        list(recorded.rescored(tmp_path))


def test_a_schedules_row_without_its_chat_is_refused(tmp_path: Path) -> None:
    rows = _schedules_run(tmp_path, {"case": "daily-9", "passed": True})
    with pytest.raises(recorded.RecordingError, match="lacks its chat") as caught:
        list(recorded.rescored(rows))
    assert caught.value.line == 1


def test_a_request_out_of_order_or_of_no_row_is_refused(tmp_path: Path) -> None:
    other = {**ROW, "case": "nodata-03"}
    rows = json.dumps(ROW) + "\n" + json.dumps(other) + "\n"
    late = '{"case": "nodata-03", "turn": 0}\n{"case": "nodata-04", "turn": 0}\n'
    _complex_run(tmp_path, rows, late)
    with pytest.raises(recorded.RecordingError, match="nodata-04 out of order") as caught:
        list(recorded.rescored(tmp_path))
    assert caught.value.line == 2
    _complex_run(tmp_path, json.dumps(ROW) + "\n", '{"case": "nodata-02", "turn": 0}\n')
    with pytest.raises(recorded.RecordingError, match="nodata-02: no row reads it"):
        list(recorded.rescored(tmp_path))


def test_a_folder_with_no_run_or_a_run_with_no_or_a_bad_report_is_refused(tmp_path: Path) -> None:
    with pytest.raises(recorded.RecordingError, match="no run's rows"):
        recorded.runs(tmp_path)
    rows = tmp_path / "cx.jsonl"
    rows.write_text("")
    with pytest.raises(recorded.RecordingError, match="no report beside"):
        recorded.runs(tmp_path)
    rows.with_suffix(".json").write_text("{")
    with pytest.raises(recorded.RecordingError, match="not JSON"):
        recorded.runs(tmp_path)
    rows.with_suffix(".json").write_text('{"suite": "skills"}')
    with pytest.raises(recorded.RecordingError, match="suite 'skills'"):
        recorded.runs(tmp_path)


def test_the_rescore_command_says_a_bad_recording_and_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _complex_run(tmp_path, "[1]\n")
    assert recorded.main(["rescore", str(tmp_path)]) == 2
    assert f"{path}:1: a list, not a JSON object" in caplog.text


def test_a_turn_without_an_expectation_is_not_scored() -> None:
    turn = cx.Turn("Noted.")
    with pytest.raises(ValueError, match="no expectation"):
        cx.turn_score(turn, {"turn": 3, "native": [], "calls": [], "scored_with": {}}, [], "", [],
                      kind="react", kept={}, history="thread")  # fmt: skip
