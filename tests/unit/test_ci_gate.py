"""CI's ``gates`` job (``.github/workflows/ci.yml``): its script, run as the job runs it
(``bash -e``) with the ``needs`` GitHub gives it, against a stand-in ``gh`` that answers each
read in turn — the run's jobs, or the API's ``502`` — and a ``sleep`` that only counts. Every
job of both Pythons a success (``needs``): it passes with no read. Else every job of its Python
must have ended in ``success``; a read that fails, a job not listed yet or a conclusion not
published yet is read again, never taken for the answer."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

ROOT: Final = Path(__file__).resolve().parents[2]
SHARDS: Final = 6
NAMES: Final = (
    "checks (Python 3.12)",
    "coverage (Python 3.12)",
    "examples (Python 3.12)",
    *(f"tests (Python 3.12, shard {i})" for i in range(1, SHARDS + 1)),
)
GH: Final = """#!/bin/bash
n=$(cat "$HERE/count" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$HERE/count"
answer=$(sed -n "${n}p" "$HERE/answers"); [ -n "$answer" ] || answer=$(tail -n 1 "$HERE/answers")
if [ "$answer" = 502 ]; then echo "gh: Server Error (HTTP 502)" >&2; exit 1; fi
cat "$HERE/$answer.json"
"""

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("jq") is None, reason="needs bash and jq"
)


def _gate() -> str:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["gates"]["steps"]
    return next(s["run"] for s in steps if s.get("name", "").startswith("Every gate passed"))


def _jobs(**conclusions: Any) -> dict[str, Any]:
    """The run's jobs: each of the Python's ``success`` but as ``conclusions`` say (by shard,
    ``shard_2=None``; ``missing`` leaves the first out), and another Python's failed one."""
    jobs = [{"name": n, "conclusion": conclusions.get(f"shard_{n[-2]}", "success")} for n in NAMES]
    if conclusions.get("missing"):
        jobs = jobs[1:]
    return {"jobs": [*jobs, {"name": "tests (Python 3.13, shard 1)", "conclusion": "failure"}]}


ANSWERS: Final = {
    "ok": _jobs(),
    "failed": _jobs(shard_3="failure"),
    "null": _jobs(shard_2=None),
    "short": _jobs(missing=True),
}


#: ``needs`` as GitHub gives it when a job of either Python did not succeed.
FAILED_NEEDS: Final = {
    "checks": {"result": "success", "outputs": {}},
    "tests": {"result": "failure", "outputs": {}},
    "coverage": {"result": "skipped", "outputs": {}},
    "examples": {"result": "success", "outputs": {}},
}


def _run(
    tmp_path: Path, *answers: str, needs: dict[str, Any] = FAILED_NEEDS
) -> tuple[int, int, str]:
    """The gate run with ``needs`` against ``answers`` (one a read, the last again): its exit,
    the reads it made and the last line it said."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "gh").write_text(GH)
    (bin_ / "sleep").write_text("#!/bin/bash\n")
    for tool in bin_.iterdir():
        tool.chmod(0o755)
    for name, jobs in ANSWERS.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(jobs))
    (tmp_path / "answers").write_text("\n".join(answers) + "\n")
    (tmp_path / "gate.sh").write_text(_gate())
    env = {
        "PATH": f"{bin_}:/usr/bin:/bin",
        "HERE": str(tmp_path),
        "PYTHON": "3.12",
        "TEST_SHARDS": str(SHARDS),
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "1",
        "NEEDS": json.dumps(needs),
    }
    done = subprocess.run(
        ["bash", "-e", "gate.sh"],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # in the order said, as the job's log has them
        text=True,
        timeout=60,
        check=False,
    )
    said = done.stdout.strip().splitlines()
    count = tmp_path / "count"
    reads = int(count.read_text()) if count.exists() else 0
    return done.returncode, reads, said[-1] if said else ""


def test_every_job_of_both_pythons_a_success_passes_with_no_read_of_the_api(
    tmp_path: Path,
) -> None:
    """The API down (every read a ``502``) does not hold a run whose every job passed."""
    passed = {name: {"result": "success", "outputs": {}} for name in FAILED_NEEDS}
    code, reads, said = _run(tmp_path, "502", needs=passed)
    assert (code, reads) == (0, 0)
    assert said == "every job of both Pythons passed: checks, coverage, examples, tests"


@pytest.mark.parametrize(
    ("answers", "reads"),
    [
        (("ok",), 1),
        (("502", "502", "ok"), 3),  # the API's 5xx: read again
        (("null", "ok"), 2),  # a conclusion not published yet
        (("short", "ok"), 2),  # a job not listed yet
    ],
)
def test_the_gate_passes_once_every_job_is_read_a_success(
    tmp_path: Path, answers: tuple[str, ...], reads: int
) -> None:
    assert _run(tmp_path, *answers)[:2] == (0, reads)


@pytest.mark.parametrize(
    ("answers", "said"),
    [
        (("failed",), "failure tests (Python 3.12, shard 3)"),
        (("502", "failed"), "failure tests (Python 3.12, shard 3)"),
        (("502",), "the jobs could not be read in 12 reads"),
        (("null", "502"), "the jobs could not be read in 12 reads"),
        (("null",), "the null job above never got a conclusion in 12 reads"),
        (("short",), f"expected {3 + SHARDS} jobs"),
    ],
)
def test_the_gate_fails_on_a_failed_job_or_an_answer_it_never_got(
    tmp_path: Path, answers: tuple[str, ...], said: str
) -> None:
    code, _, last = _run(tmp_path, *answers)
    assert (code, last) == (1, said)
