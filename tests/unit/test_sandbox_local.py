"""``LocalFolders``: a run's working folder on this machine, with no isolation — what the
harness gives an agent that has no shell of its own (``sandbox.local``). A command runs with
``sh -c`` as the service's own user, in the run's folder; the run's kept results, named at
``/large_tool_results``, are files of that folder."""

from __future__ import annotations

import os
import site
from pathlib import Path

import pytest

from trellis.contracts import ToolError
from trellis.harness.sandbox import SandboxLost, SandboxRef, SandboxSpec
from trellis.harness.sandbox.base import RUN, SKILLS, SKILLS_PATH, TENANT
from trellis.harness.sandbox.isolation import READ_MAX_BYTES, RESULTS_PATH
from trellis.harness.sandbox.local import GONE, LABELS, RESULTS, ROOT, LocalFolders, default_root


def ref(name: str = "trellis-run-1", **labels: str) -> SandboxRef:
    return SandboxRef(provider="local", id=name, labels={RUN: "run-1", TENANT: "acme", **labels})


@pytest.fixture
def folders(tmp_path: Path) -> LocalFolders:
    return LocalFolders(tmp_path / "runs")


def test_the_default_root_is_under_the_systems_temporary_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    assert default_root() == tmp_path / ROOT
    assert LocalFolders().root == tmp_path / ROOT and LocalFolders.name == "local"


async def test_a_command_runs_in_the_runs_own_folder_as_the_service(folders: LocalFolders) -> None:
    box = await folders.create(ref(), SandboxSpec(files={"data/in.txt": "seven", "b.bin": b"\x00"}))
    ran = await box.exec(
        'pwd; cat data/in.txt; id -u; printf "%s" "$GIVEN"; echo oops >&2', env={"GIVEN": "x"}
    )
    assert ran.exit_code == 0 and ran.stderr == "oops\n" and ran.duration_ms is not None
    assert ran.stdout == f"{box.home}\nseven{os.geteuid()}\nx"
    assert box.home == folders.root / "trellis-run-1" and box.ref == ref()
    assert await box.read("b.bin") == b"\x00"
    assert (await box.exec("exit 3")).exit_code == 3
    assert (await box.exec("kill -9 $$")).exit_code == 137  # 128 + the signal, as a shell says it


async def test_home_and_the_temporary_folder_are_the_runs_own(
    folders: LocalFolders, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``~`` and ``TMPDIR`` of a command are folders of the run's: a model's ``cd ~`` or
    ``~/review.json`` stays in the run's folder, never the service's home. What reads the
    service's own (Python's user packages, the caches, git's identity) still finds it."""
    real = tmp_path / "service-home"
    (real / ".cache").mkdir(parents=True)
    (real / ".gitconfig").write_text("[user]\n\tname = Service\n")
    monkeypatch.setenv("HOME", str(real))
    for name in ("XDG_CACHE_HOME", "PYTHONUSERBASE", "GIT_CONFIG_GLOBAL"):
        monkeypatch.delenv(name, raising=False)
    box = await folders.create(ref())
    ran = await box.exec(
        'cd ~ && pwd && echo x > ~/review.json && mktemp && printf "%s\n" "$XDG_CACHE_HOME" '
        '"$GIT_CONFIG_GLOBAL" && python3 -c "import site; print(site.getuserbase())"'
    )
    assert ran.exit_code == 0, ran.stderr
    home, made, cache, git, base = ran.stdout.splitlines()
    assert home == str(box.home) and (box.home / "review.json").is_file()
    assert Path(made).parent == box.home / ".tmp"
    assert (cache, git) == (str(real / ".cache"), str(real / ".gitconfig"))
    assert base == site.getuserbase()  # the service's own
    assert sorted(p.name for p in real.iterdir()) == [".cache", ".gitconfig"]  # nothing left
    (real / ".gitconfig").unlink()  # a service with no git identity: none is named
    assert (await box.exec('printf "%s" "${GIT_CONFIG_GLOBAL-unset}"')).stdout == "unset"
    given = await box.exec('printf "%s" "$HOME"', env={"HOME": "/given"})
    assert given.stdout == "/given"  # a caller's own environment stands


async def test_a_folder_made_again_keeps_its_files_and_takes_no_new_ones(
    folders: LocalFolders,
) -> None:
    box = await folders.create(ref(), SandboxSpec(files={"a.txt": "first"}))
    await box.write("deep/er/b.txt", b"made")
    again = await folders.create(ref(), SandboxSpec(files={"a.txt": "second"}))
    assert await again.read("a.txt") == b"first" and await again.read("deep/er/b.txt") == b"made"
    bare = await folders.create(ref("trellis-run-2"))  # no spec: no files but its own two
    assert sorted(p.name for p in bare.home.iterdir()) == [RESULTS, "outputs"]


async def test_a_command_past_its_time_is_killed_with_every_process_of_it(
    folders: LocalFolders,
) -> None:
    box = await folders.create(ref())
    with pytest.raises(TimeoutError):
        await box.exec("(sleep 30; echo late > late.txt) & sleep 30", timeout=0.3)
    listed = (await box.exec("sleep 0.5; ls")).stdout
    assert listed == "outputs\n"  # its child wrote nothing: it is gone


async def test_a_kept_result_is_a_file_of_the_folder_named_as_the_model_names_it(
    folders: LocalFolders,
) -> None:
    box = await folders.create(ref())
    await box.write(f"{RESULTS_PATH}/rows.csv", b"sku,units\nA,7\n")
    assert (await box.exec(f"ls {box.home}/{RESULTS}")).stdout == "rows.csv\n"  # there, alone
    assert await box.read(f"{RESULTS_PATH}/rows.csv") == b"sku,units\nA,7\n"
    counted = await box.exec(f"tail -n +2 {RESULTS_PATH}/rows.csv | wc -l")
    assert counted.stdout.strip() == "1"


#: Commands that name the run's outputs folder by its absolute path, and the same commands as the
#: folder runs them (``{out}``: the folder's own ``outputs``).
NAMED = {
    "cd /outputs": "cd {out}",
    "mkdir -p /outputs && cd /outputs": "mkdir -p {out} && cd {out}",
    "echo x >/outputs/a.txt": "echo x >{out}/a.txt",
    "python3 -c \"open('/outputs/a.png', 'wb')\"": "python3 -c \"open('{out}/a.png', 'wb')\"",
    'plot --out=/outputs/x.svg; ls "/outputs"': 'plot --out={out}/x.svg; ls "{out}"',
    "cp a.csv /outputs": "cp a.csv {out}",
    "/outputs/run.sh 2>/outputs/err.log": "{out}/run.sh 2>{out}/err.log",
    "ls -d ~/outputs /outputs": "ls -d ~/outputs {out}",
    "python3 - <<EOF\nplt.savefig(f'/outputs/{n}.png')\nEOF": (
        "python3 - <<EOF\nplt.savefig(f'{out}/{n}.png')\nEOF"
    ),
    "python3 -c \"import os; os.path.join('/outputs', n)\"": (
        "python3 -c \"import os; os.path.join('{out}', n)\""
    ),
    """jq -n '{"path": "/outputs/a", "all": ["/outputs"]}'""": (
        """jq -n '{"path": "{out}/a", "all": ["{out}"]}'"""
    ),
}
#: Commands naming another folder called ``outputs``: as they are.
OTHERS = (
    "ls ./outputs/a outputs/b",
    "cp a /mnt/outputs/a /mnt/user-data/outputs/b",
    "ls /outputs_v2/a /outputs.old",
    'ls "$HOME/outputs" ~/outputs',
    'cp a "$PWD"/outputs/b; cd "$(dirname "$0")"/outputs',  # a closed string's end
    "python3 -c \"open(os.getcwd() + '/outputs/a.png', 'wb')\"",  # joined to another
    'node -e \'fs.writeFileSync(process.cwd()+"/outputs/a.txt", "x")\'',
    "ls */outputs `pwd`/outputs/x $(pwd)/outputs file:///outputs/a",
    "echo hello'/outputs' ab'/outputs'",
)


@pytest.mark.parametrize("command", list(NAMED))
async def test_a_command_naming_the_outputs_folder_by_its_root_path_is_read_as_the_runs(
    folders: LocalFolders, command: str
) -> None:
    """A model whose framework names every file from the root (Deep Agents') writes the user's
    file at ``/outputs``, as it reads a kept result at ``/large_tool_results``: on a plain host
    nothing is at that path but the machine's own, which every run shares — read as the run's
    folder's ``outputs`` (the live chart case: three adapters' charts left at the machine's
    root, never given to the user)."""
    box = await folders.create(ref())
    assert box.placed(command) == NAMED[command].replace("{out}", f"{box.home}/outputs")


@pytest.mark.parametrize("command", OTHERS)
async def test_a_command_naming_another_outputs_folder_is_left_as_it_is(
    folders: LocalFolders, command: str
) -> None:
    box = await folders.create(ref())
    assert box.placed(command) == command
    assert box.placed(f"ls {box.home}/outputs") == f"ls {box.home}/outputs"  # its own: once


async def test_a_skill_written_at_its_root_path_runs_there_and_is_no_file_of_the_user(
    folders: LocalFolders,
) -> None:
    """A skill the run read is written at ``/skills/<name>/`` (``SKILLS_PATH``), the path Deep
    Agents' listing and ``load_skill`` name: on a plain host it is the run's hidden ``.skills``
    folder — a command naming that path runs the script there, and finds the file beside it;
    another folder called ``skills`` is left as it is."""
    box = await folders.create(ref())
    await box.write(f"{SKILLS_PATH}/report/scripts/total.py", b"print(open('../data/n').read())")
    await box.write(f"{SKILLS_PATH}/report/data/n", b"41")
    ran = await box.exec(f"cd {SKILLS_PATH}/report/scripts && python3 total.py")
    assert ran.stdout.strip() == "41", ran.stderr
    assert (box.home / SKILLS / "report" / "data" / "n").read_bytes() == b"41"
    assert box.placed("ls /skills /skills_v2 ./skills ~/skills /mnt/skills") == (
        f"ls {box.home}/{SKILLS} /skills_v2 ./skills ~/skills /mnt/skills"
    )
    assert box.placed("ls /outputs/skills /skills/outputs") == (
        f"ls {box.home}/outputs/skills {box.home}/{SKILLS}/outputs"
    )


def cleared(*names: str) -> list[str]:
    """Which of ``names`` the machine's own ``/outputs`` holds — each removed."""
    found = [n for n in names if Path("/outputs", n).exists()]
    for name in found:
        Path("/outputs", name).unlink()
    return found


async def test_a_file_written_at_the_root_outputs_is_in_the_runs_folder_not_the_machines(
    folders: LocalFolders,
) -> None:
    box = await folders.create(ref())
    name = f"trellis-test-{os.getpid()}-{id(box)}.txt"
    try:
        ran = await box.exec(f"mkdir -p /outputs && echo made > /outputs/{name}")
        await box.write(f"/outputs/w-{name}", b"written")
        assert ran.exit_code == 0, ran.stderr
        assert sorted(p.name for p in (box.home / "outputs").iterdir()) == [name, f"w-{name}"]
        assert await box.read(f"/outputs/{name}") == b"made\n"
    finally:  # nothing left at the machine's root (what an unfixed folder wrote, removed)
        left = cleared(name, f"w-{name}")
    assert left == []


async def test_a_file_that_cannot_be_read_says_why(
    folders: LocalFolders, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = await folders.create(ref(), SandboxSpec(files={"big.txt": "12345"}))
    with pytest.raises(ToolError, match=r"no file missing\.txt"):
        await box.read("missing.txt")
    with pytest.raises(ToolError, match="is not a file"):
        await box.read(RESULTS)
    monkeypatch.setattr("trellis.harness.sandbox.local.READ_MAX_BYTES", 4)
    with pytest.raises(ToolError, match="more than the 4 bytes"):
        await box.read("big.txt")
    assert READ_MAX_BYTES > 4


async def test_folders_are_found_by_their_labels_and_removed_with_their_run(
    folders: LocalFolders,
) -> None:
    assert await folders.labelled({TENANT: "acme"}) == []  # no folder yet: no root either
    one = await folders.create(ref())
    await folders.create(ref("trellis-run-2", **{RUN: "run-2"}))
    await folders.create(ref("trellis-run-3", **{TENANT: "other"}))
    found = await folders.labelled({TENANT: "acme"})
    assert [f.id for f in found] == ["trellis-run-1", "trellis-run-2"]
    assert found[0] == ref() and await folders.labelled({RUN: "run-2", TENANT: "other"}) == []
    assert (await folders.attach(ref())).home == one.home
    await folders.delete(ref())
    await folders.delete(ref())  # gone already: nothing to do
    assert not one.home.exists()
    assert [f.id for f in await folders.labelled({TENANT: "acme"})] == ["trellis-run-2"]
    with pytest.raises(SandboxLost, match="trellis-run-1 is gone"):
        await folders.attach(ref())
    with pytest.raises(SandboxLost):
        await one.exec("ls")


async def test_a_delete_leaves_a_folder_made_again_since_it_was_listed(tmp_path: Path) -> None:
    """Two workers on one root: one listed the folder, then the other's turn took it."""
    one, other = LocalFolders(tmp_path), LocalFolders(tmp_path)
    await one.create(ref())
    [listed] = await one.labelled({TENANT: "acme"})
    newer = ref(**{RUN: "run-2"})
    box = await other.create(newer)
    await box.write("kept.txt", b"the turn's")
    await one.delete(listed)
    assert await box.read("kept.txt") == b"the turn's"
    assert await one.labelled({TENANT: "acme"}) == [newer]
    await one.delete(newer)
    assert await one.labelled({TENANT: "acme"}) == [] and not box.home.exists()


async def test_a_folder_whose_label_was_cut_short_is_still_removed_with_its_run(
    folders: LocalFolders,
) -> None:
    box = await folders.create(ref())
    [label] = (folders.root / LABELS).glob("*/*.json")
    label.write_text('{"cut')
    await folders.delete(ref())
    assert not box.home.exists() and not label.exists()


async def test_what_a_dead_process_was_removing_goes_with_the_next_delete(
    folders: LocalFolders,
) -> None:
    left = folders.root / f"{GONE}left" / "outputs"
    left.mkdir(parents=True)
    await folders.create(ref())
    await folders.delete(ref())
    assert [p.name for p in folders.root.iterdir()] == [LABELS]


async def test_a_name_never_leaves_the_root(folders: LocalFolders) -> None:
    box = await folders.create(ref("../../outside"))
    assert box.home == folders.root / "outside"
