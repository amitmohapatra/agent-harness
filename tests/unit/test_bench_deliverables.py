"""The deliverables cases (``benchmark.cost.deliverables``): files an arm's own shell makes in
``outputs/`` — csv, xlsx, pdf, png — reaching its user as a UI gets them: the run's AG-UI
``file`` event, the url it names fetched as the run's user (the bytes written) and refused to
another, still there after a later run. Free: the scripted model runs the real command."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import deliverables as d
from benchmark.cost import run as runner
from trellis import Settings


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))


def test_the_command_writes_each_file_well_formed_and_its_manifest_says_so(tmp_path: Path) -> None:
    subprocess.run(["sh", "-c", d.command()], cwd=tmp_path, check=True, capture_output=True)
    out = tmp_path / "outputs"
    wrote = d.said((out / d.MANIFEST).read_text())
    assert sorted(wrote) == sorted(d.FILES)
    for name in d.FILES:
        data = (out / name).read_bytes()
        assert wrote[name]["sha256"] == d.sha(data) and wrote[name]["size"] == len(data)
        assert d.well_formed(name, data)[0], name


def test_a_damaged_or_wrong_file_is_not_well_formed(tmp_path: Path) -> None:
    subprocess.run(["sh", "-c", d.command()], cwd=tmp_path, check=True, capture_output=True)
    png = (tmp_path / "outputs" / "chart.png").read_bytes()
    assert d.well_formed("chart.png", png[:16] + b"\0\0\0\1\0\0\0\1" + png[24:]) == (
        False,
        "png 1x1",
    )
    assert not d.well_formed("sales.csv", b"region,units\nnorth,42\n")[0]
    assert not d.well_formed("report.pdf", b"%PDF-1.4 /Type /Page /Type /Page")[0]
    assert d.well_formed("sales.xlsx", b"not a zip") == (False, "unreadable: BadZipFile")
    assert d.delivered(None, "chart.png") == (False, "no file event checked")


def test_the_sales_files_hold_the_worlds_own_units_by_region() -> None:
    """The turn calls them "the sales files": an arm that checks ``sales_summary`` by region
    finds the same units, so it has no reason to refuse to write them."""
    from benchmark.cost import retail

    found = json.loads(retail.sales_summary.fn("region", "units"))
    assert dict(d.ROWS) == {r["key"]: r["value"] for r in found["rows"]}
    assert sum(r["value"] for r in found["rows"]) == d.TOTAL


def test_a_case_after_a_deliverables_case_has_the_harnesss_own_default_shell_again() -> None:
    from trellis.harness import sandbox as given

    d.install("local")
    assert "default" in given._DEFAULT
    d.install("")  # what run_case does before any other case with code
    assert "default" not in given._DEFAULT  # default_sandbox() makes the harness's own anew


async def ran(case: cx.Case) -> dict[str, Any]:
    h = runner.harness()
    try:
        row, _ = await cx.run_case(
            h, case, model=cx.scripted_model(case, coding=True), history="thread", window=None,
            max_steps=12, run_seconds=120, spend=cx.Spend(None, None), tag="dlv", adapter="react",
        )  # fmt: skip
    finally:
        await h.aclose()
    return row


def local_case() -> cx.Case:
    return next(c for c in cx.cases() if c.id == "deliver-local-execute")


async def test_each_file_the_shell_writes_reaches_its_user_as_a_ui_gets_it(offline: None) -> None:
    row = await ran(local_case())
    first, again, second = row["turns"]
    assert [c["ok"] for t in row["turns"] for c in t["checks"]] == [True] * 13
    chart = first["delivered"]["files"]["chart.png"]
    assert chart["content_type"] == "image/png" and chart["fetched"] == 200
    assert chart["same_bytes"] and chart["other_user"] == 404 and chart["form"] == "png 320x200"
    # the next run, in a new sandbox, is told where the chart is kept
    assert again["checks"][1]["found"][0].startswith("/files/run_")
    # the same user's second chat made its own; the first chat's files are still as written
    assert second["delivered"]["earlier_intact"] is True


def test_where_the_chart_is_kept_is_checked_in_what_the_harness_told_a_cli_run() -> None:
    again = local_case().turns[1]

    def told(context: str) -> list[bool]:
        checks = cx.checked(again, "completed", None, 1, adapter="claude", told=context)
        return [c["ok"] for c in checks if c["check"] == "told"]

    assert told("Files kept for you:\n- /files/run_ab12/chart.png (image/png)") == [True]
    assert told("Files kept for you:\n- /files/run_ab12/sales.csv") == [False]


async def test_a_file_written_outside_outputs_is_not_delivered_and_fails_its_check(
    offline: None,
) -> None:
    case = local_case()
    first = case.turns[0]
    elsewhere = f"mkdir -p kept && cd kept && {d.command()}"
    turn = dataclasses.replace(first, calls=((("execute", {"command": elsewhere}),),))
    row = await ran(dataclasses.replace(case, turns=(turn,)))
    checks = row["turns"][0]["checks"]
    assert [c["check"] for c in checks if not c["ok"]] == ["delivered"] * 4
    assert {c["found"]["listed"] for c in checks if c["check"] == "delivered"} == {False}


async def test_claudes_own_bash_in_its_folder_delivers_each_file_as_a_ui_gets_it(
    offline: None, tmp_path: Path
) -> None:
    """The scripted Claude CLI (``freeconv.fake_claude``: its ``Bash`` run for real in the
    CLI's folder, ``"run": true``), never the real one."""
    from benchmark.cost import freeconv as fc

    case = next(c for c in cx.cases() if c.id == "deliver-local-Bash")
    made, _, again = case.turns
    script = [
        [{"builtin": "Bash", "args": made.calls[0][0][1], "run": True}, {"text": "123"}],
        [{"text": "It is chart.png, kept with the run's files."}],
        [{"builtin": "Bash", "args": again.calls[0][0][1], "run": True}, {"text": "123"}],
    ]
    keyed = tmp_path / "keyed.json"
    keyed.write_text(json.dumps([[t.text, s] for t, s in zip(case.turns, script, strict=True)]))
    h = runner.harness()
    try:
        row, _ = await cx.run_case(
            h, case, model=cx.scripted_model(case, keyed=True), history="thread", window=None,
            max_steps=12, run_seconds=120, spend=cx.Spend(None, None), tag="dlv",
            adapter="claude", adapt=fc.fake_claude(keyed, tmp_path / "sessions"),
        )  # fmt: skip
    finally:
        await h.aclose()
    # what the scripted CLI's model was sent is not captured: the "has" probe is not this
    # test's (a paid Claude run's requests are not seen at all: no "has" probe is checked)
    checks = [
        (c["check"], c["ok"])
        for t in row["turns"]
        for c in t["checks"]
        if not c["check"].startswith("has")
    ]
    assert (
        checks
        == [("ends", True)]
        + [("delivered", True)] * 4
        + [("ends", True), ("told", True), ("ends", True)]
        + [("delivered", True)] * 4
    )
    assert row["turns"][2]["delivered"]["earlier_intact"] is True
