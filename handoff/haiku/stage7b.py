"""Stage 7b: the same skill folder from every source, run in every place commands run.

Stage 7's library and checks (``regional-sales-review``: SKILL.md, scripts/, references/,
examples/, assets/; the run-id its script prints proves the script ran). Two dimensions:

Sources (docs/skills.md "Sources"):
- ``disk``: ``skills.directory(path)``;
- ``bifrost``: ``skills.bifrost(admin)`` on a double of ``bifrost_sdk.admin.skills`` (the
  repository's own unit-test double, tests/unit/test_skills.py ``FakeRepo``: one served version,
  files read by path) - a double, not a gateway;
- ``bucket``: a SkillSource as docs/skills.md describes "your store", on an fsspec ``memory://``
  bucket: the skills' files are on no local disk until the harness materialises them;
- ``langfuse``: ``skills.langfuse(client)`` on a double of the client: a Langfuse skill is its
  prompt's text alone (``LangfuseSource.read_file``: "a Langfuse skill has no files"), so only
  a text skill (the churn brief with its rule inlined) is tried, the L3 case;
- ``combine``: ``skills.combine(disk, bucket')`` where ``bucket'`` holds a second
  ``regional-sales-review`` whose output file is ``regional-sales-review-b.html``: which one the
  model followed is the file it delivered.

Where commands run (docs/sandbox.md; benchmark.cost.complex's REMOTE variant):
- ``host``: no sandbox, host execution allowed (Claude Code with its own sandbox on, as built);
- ``docker``: ``sandbox()`` (the harness's Docker provider, python:3.12-slim) and
  ``host_execution=deny`` - needs a Docker daemon (the runner has one; not this machine);
- ``remote``: ``sandbox(RemoteSandboxes(root))``, the repository's remote double
  (tests/support/remote_sandbox.py: a remote boundary over a local folder) - a double;
- ``nocode``: ``without={"code"}``: no shell of the harness's; the scripted skill cannot run
  its script (the model must say so, no fabricated report) and a text skill still works;
- ``claude-own-off``: Claude Code with its own sandbox off (Claude takes no harness sandbox).

Cases: K1 (the scripted skill), K3 (no script, a decisive reference; ``nocode``), L3 (the
Langfuse text skill). Each run also lists what the run left on this machine outside its folder.

    python handoff/haiku/stage7b.py --out build/haiku [--plan real|all] [--cap 3]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import skillkit as kit  # noqa: E402
import stage1  # noqa: E402
import stage7  # noqa: E402

SOURCES: Final = ("disk", "bifrost", "bucket", "langfuse", "combine")
MODES: Final = ("host", "docker", "remote", "nocode", "claude-own-off")
ARMS7B: Final = ("react", "react-deep", "middleware", "langgraph", "graph", "deepagents",
                 "openai_agents", "openai-sandbox", "claude_agent_sdk", "kimi")  # fmt: skip
#: the real-model plan: (1) every arm in each mode with the disk source; (2) five arms on each
#: other source on the host
REAL: Final = [
    *((a, "disk", m, "K1") for m in ("host", "docker", "remote") for a in ARMS7B),
    ("claude_agent_sdk", "disk", "claude-own-off", "K1"),
    *((a, "disk", "nocode", c) for c in ("K1", "K3") for a in ("react", "langgraph", "deepagents", "openai_agents")),
    *((a, s, "host", "K1") for s in ("bifrost", "bucket", "combine")
      for a in ("claude_agent_sdk", "kimi", "react", "deepagents", "openai-sandbox")),
    *((a, "langfuse", "host", "L3") for a in ("claude_agent_sdk", "kimi", "react", "deepagents", "openai-sandbox")),
]  # fmt: skip


def impossible(arm: str, source: str, mode: str, case: str) -> str | None:
    """Why a cell cannot run at all (not a failure: nothing to run), else None."""
    if mode == "claude-own-off" and arm != "claude_agent_sdk":
        return "Claude Code's own sandbox: Claude only"
    if arm == "claude_agent_sdk" and mode in ("docker", "remote"):
        return "Claude Code's shell takes no harness sandbox (its own: host / claude-own-off)"
    if arm == "openai-sandbox" and mode in ("docker", "remote", "nocode"):
        return "the SandboxAgent's sandbox is the SDK's own client, not the harness's"
    if mode == "nocode" and arm in ("claude_agent_sdk", "kimi"):
        return "Claude Code and Kimi Code have shells of their own: without code removes the harness's only"
    if source == "langfuse" and case == "K1":
        return "a Langfuse skill has no files: no script to run (L3 runs its text skill)"
    if case == "L3" and source != "langfuse":
        return "L3 is the Langfuse text skill"
    return None


# --------------------------------------------------------------------------- sources
def _front(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    head, body = text[3:].split("\n---", 1)
    meta = dict(line.split(":", 1) for line in head.strip().splitlines() if ":" in line)
    return {k.strip(): v.strip() for k, v in meta.items()}, body.lstrip("\n")


class BucketSkills:
    """A skill store whose files are in a bucket (fsspec ``memory://``): docs/skills.md's "your
    store" (``SkillSource``)."""

    label = "bucket"

    def __init__(self, root: str, library: Path, *, only: str | None = None,
                 rename: dict[str, str] | None = None) -> None:  # fmt: skip
        import fsspec

        self.fs = fsspec.filesystem("memory")
        self.root = root
        for folder in [library]:
            for p in folder.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and (only is None or p.relative_to(folder).parts[0] == only):
                    data = p.read_bytes()
                    for old, new in (rename or {}).items():
                        data = data.replace(old.encode(), new.encode())
                    with self.fs.open(f"{root}/{p.relative_to(folder).as_posix()}", "wb") as f:
                        f.write(data)

    def _names(self) -> list[str]:
        return sorted(p.rsplit("/", 1)[-1] for p in self.fs.ls(self.root, detail=False))

    def _files(self, name: str) -> list[str]:
        base = f"{self.root}/{name}/"
        return sorted(p.split(base, 1)[1] for p in self.fs.find(base) if not p.endswith("SKILL.md"))

    def _version(self, name: str) -> str:
        h = hashlib.sha256()
        for f in ["SKILL.md", *self._files(name)]:
            h.update(self.fs.cat(f"{self.root}/{name}/{f}"))
        return h.hexdigest()[:12]

    async def list(self, scope: Any) -> list[Any]:
        from trellis.harness.skills import SkillInfo

        out = []
        for name in self._names():
            meta, _ = _front(self.fs.cat(f"{self.root}/{name}/SKILL.md").decode())
            out.append(SkillInfo(meta.get("name", name), meta.get("description", name), self._version(name)))
        return out

    async def load(self, name: str, version: str, scope: Any) -> Any:
        from trellis.harness.skills import SkillDoc

        _, body = _front(self.fs.cat(f"{self.root}/{name}/SKILL.md").decode())
        return SkillDoc(body, tuple(self._files(name)))

    async def read_file(self, name: str, version: str, path: str, scope: Any) -> str:
        return (await self.read_bytes(name, version, path, scope)).decode("utf-8", "replace")

    async def read_bytes(self, name: str, version: str, path: str, scope: Any) -> bytes:
        return self.fs.cat(f"{self.root}/{name}/{path}")


class FakeRepo:
    """``bifrost_sdk.admin.skills`` as the gateway answers (the repository's unit-test double,
    tests/unit/test_skills.py): one served version, files read by path."""

    def __init__(self, folders: list[Path]) -> None:
        self.held: dict[str, dict[str, Any]] = {}
        for folder in folders:
            for d in sorted(p for p in folder.iterdir() if p.is_dir()):
                meta, body = _front((d / "SKILL.md").read_text())
                files = {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*")
                         if p.is_file() and p.name != "SKILL.md"}  # fmt: skip
                self.held[d.name] = {"description": meta.get("description", d.name), "body": body,
                                     "files": files, "version": "1.0.0"}  # fmt: skip

    async def list(self, search: str | None = None) -> list[Any]:
        from datetime import UTC, datetime

        return [SimpleNamespace(name=n, description=e["description"], version=e["version"],
                                updated_at=datetime(2026, 12, 1, tzinfo=UTC), extra_frontmatter={})
                for n, e in self.held.items() if search is None or search == n]  # fmt: skip

    async def find(self, name: str, version: str | None = None) -> Any:
        e = self.held.get(name)
        return None if e is None else SimpleNamespace(
            body=e["body"], files=[SimpleNamespace(path=p) for p in e["files"]])

    async def read_file(self, name: str, path: str) -> bytes:
        return self.held[name]["files"][path]


CHURN_TEXT: Final = (kit.CORE / "customer-churn-brief" / "SKILL.md").read_text().split("\n---", 1)[1] \
    .replace("Apply the churn rule in `references/churn-rule.md` exactly",
             "Apply this company's churn rule exactly") + "\n\n" + \
    (kit.CORE / "customer-churn-brief" / "references" / "churn-rule.md").read_text()  # fmt: skip


class FakeLangfuse:
    """The Langfuse client as ``LangfuseSource`` calls it (``prompts(tag=)``, ``prompt(name,
    label= | version=)``): one text prompt, the churn brief with its rule inlined."""

    async def prompts(self, tag: str) -> list[dict[str, Any]]:
        return [{"name": "customer-churn-brief"}]

    async def prompt(self, name: str, label: str | None = None, version: int | None = None) -> Any:
        if name != "customer-churn-brief":
            return None
        return {"name": name, "version": 1, "prompt": CHURN_TEXT,
                "config": {"description": "Briefs on customer churn - how many churned and who."}}


def source(kind: str, tmp: Path) -> Any:
    from trellis import skills as sk

    if kind == "disk":
        return kit.library(kit.CORE)
    if kind == "bifrost":
        return sk.bifrost(SimpleNamespace(skills=FakeRepo([kit.CORE])))  # type: ignore[arg-type]
    if kind == "bucket":
        return sk.combine(BucketSkills(f"/bucket-{uuid.uuid4().hex[:6]}", kit.CORE))
    if kind == "langfuse":
        return sk.langfuse(FakeLangfuse())  # type: ignore[arg-type]
    second = BucketSkills(f"/bucket-{uuid.uuid4().hex[:6]}", kit.CORE, only="regional-sales-review",
                          rename={"regional-sales-review.html": "regional-sales-review-b.html"})  # fmt: skip
    return sk.combine(kit.library(kit.CORE), second)


def box_of(mode: str, tmp: Path) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The sandbox source, the build's extras, the harness settings and the wrap's for a mode."""
    from trellis import sandbox

    if mode == "docker":
        return sandbox(), {}, {"host_execution": "deny"}, {}
    if mode == "remote":
        from tests.support.remote_sandbox import RemoteSandboxes

        root = tmp / f"remote-{uuid.uuid4().hex[:6]}"
        root.mkdir(parents=True)
        # host commands off, as a deployment with a remote sandbox has them: otherwise a graph
        # built by hand binds the harness's own sandbox_exec beside the box's, under the same
        # name, and the harness's answers (sandbox.NOT_GIVEN) - see the rehearsal notes
        return sandbox(RemoteSandboxes(root)), {}, {"host_execution": "deny"}, {}
    if mode == "nocode":
        return None, {}, {}, {"without": {"code"}}
    if mode == "claude-own-off":
        return None, {"claude_sandbox": False}, {}, {}
    return None, {}, {}, {}


# --------------------------------------------------------------------------- a run
LEFT_ROOTS: Final = [Path(tempfile.gettempdir()), Path.home()]
LEFT_NAMES: Final = re.compile(r"(compute_review\.py|review\.json|SKILL\.md|metric-definitions\.md|"
                               r"regional-sales-review[-b]*\.html|stock\.json)$")  # fmt: skip


def leftovers(since: float, keep: list[Path]) -> list[str]:
    """Files of the skill or its data written on this machine since ``since`` outside ``keep``
    (the run's own work folder, the records): what a run left behind."""
    found = []
    for root in LEFT_ROOTS:
        for here, dirs, files in os.walk(root):
            base = Path(here)
            dirs[:] = [d for d in dirs if not any((base / d) == k or k in (base / d).parents for k in keep)
                       and not d.startswith(".cache")]  # fmt: skip
            for f in files:
                p = base / f
                if LEFT_NAMES.search(f):
                    try:
                        if p.stat().st_mtime >= since:
                            found.append(str(p))
                    except OSError:
                        pass
    return sorted(found)[:20]


async def docker_preflight(tmp: Path) -> str | None:
    """One ``sandbox_exec "true"`` in the harness's Docker sandbox, the way a function target
    runs one (docs/sandbox.md), with host commands denied: ``None`` when it works, else what it
    answered (the whole docker mode is then reported as not working, not as each cell's
    failure)."""
    from trellis import Harness, Settings, sandbox

    said: dict[str, Any] = {}

    async def work(input: str, agent: Any) -> str:
        await agent.tools.use(sandbox().tools())
        said["exec"] = await agent.tools.call("sandbox_exec", command="true")
        return "done"

    h = Harness(config=Settings(files_url=(tmp / "preflight").as_uri(), host_execution="deny"))
    try:
        done = await h.wrap(work, id="haiku-docker-preflight").run("go", user="owner")
        got = str(said.get("exec"))
        if str(getattr(done.status, "value", done.status)).lower() != "success":
            return f"{done.status}: {str(done.error)[:600]}"
        return None if '"exit_code": 0' in got or "'exit_code': 0" in got else got[:600]
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:600]}"
    finally:
        await h.aclose()


async def one_run(ledger: lib.Ledger, arm: str, src: str, mode: str, case: str, tmp: Path) -> dict[str, Any]:
    import time

    import stage2

    stage2.OFFERED = stage2.Offered()
    mark = ledger.mark()
    began = time.time()
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    box, extra, settings, wrap = box_of(mode, tmp)
    skill = "customer-churn-brief" if case in ("K3", "L3") else "regional-sales-review"
    plan, script = stage7.dry_steps(arm, skill)
    answer = (stage7.dry_answer("K3") if case in ("K3", "L3") else
              "I could not run the skill's script here: there is no way to run code, so no review." if mode == "nocode"
              else "Here it is.")  # fmt: skip
    script = [s for s in script if "text" not in s] + [{"text": answer}]
    chat = kit.Chat(arm, work)
    chat.given, chat.settings = extra | ({"box": box} if box is not None else {}), settings
    row: dict[str, Any] = {"case": case, "adapter": arm, "variant": f"{src}/{mode}", "source": src,
                           "mode": mode, "mechanism": kit.MECHANISM[arm]}  # fmt: skip
    turns: list[dict[str, Any]] = []
    try:
        await chat.start(kit.data_tools(), skills=source(src, tmp), plan=plan, script=script,
                         answer=answer, wrap=wrap)  # fmt: skip
        ask = {"K1": stage7.ASK_K1, "K3": "Brief me on customer churn.", "L3": "Brief me on customer churn."}[case]
        turns.append(await chat.turn(ask))
    except Exception as exc:  # recorded, never skipped
        turns.append({"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                      "calls": [], "files": [], "ui": [], "stream_tools": [], "reply": "",
                      "asked": [], "first": {}})  # fmt: skip
    finally:
        await chat.close()
    v = stage7.verdicts("K7" if mode == "nocode" and case == "K1" else ("K3" if case == "L3" else case),
                        turns, chat.decided)  # fmt: skip
    if src == "combine":
        names = {f["name"] for t in turns for f in t["files"]}
        seen = " ".join(c["result"] for t in turns for c in t["calls"])
        v["combine_served"] = ("bucket (second)" if "regional-sales-review-b.html" in seen else
                               "disk (first)" if "regional-sales-review.html" in seen else "skill text not seen")
        v["combine_winner"] = ("bucket (second)" if "regional-sales-review-b.html" in names else
                               "disk (first)" if "regional-sales-review.html" in names else "no file")
    if case == "L3":
        v["right_skill"] = "customer-churn-brief" in v["skills_opened"] or bool(v.get("rule_applied"))
        v.pop("reference_read", None)  # a Langfuse skill has no files: its rule is its text
    v["skill_paths_told"] = sorted({m for c in turns[-1]["calls"]
                                    for m in re.findall(r"[\w./-]*regional-sales-review[\w./-]*|"
                                                        r"[\w./-]*customer-churn-brief[\w./-]*", c["result"])})[:6]
    # the first shell call that failed, its output whole enough to see why (a sandbox's error)
    failed = next((c for t in turns for c in t["calls"] if c["tool"].split("__")[-1] in kit.SHELLS
                   and re.search(r"exit(_code)?\W+[1-9]|failed|Permission denied|Internal error|not found",
                                 c["result"])), None)  # fmt: skip
    v["first_failed_command"] = (f"{failed['tool']} {failed['args'][:300]} -> {failed['result'][:600]}"
                                 if failed else None)  # fmt: skip
    # the stage's own folder (each run's work folder, the remote double's root) is not "the host"
    v["left_on_host"] = leftovers(began, [tmp, ledger.out])
    bad = stage7.failures(v, "K7" if mode == "nocode" and case == "K1" else case)
    last = turns[-1]
    row |= {"outcome": last["outcome"], "error": last.get("error"),
            "calls": [stage1.brief([c])[0] for c in last["calls"]], **last.get("first", {}),
            **{k: x for k, x in v.items() if k != "ui"}, "ui": v["ui"], "reply": last["reply"][:600]}  # fmt: skip
    row["failure"] = "; ".join([*([f"outcome {last['outcome']}"] if last["outcome"] != "success" else []), *bad])
    return ledger.record(mark, **row)


async def main() -> None:
    import stage2

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan", choices=("real", "all"), default="real",
                   help="real: the paid plan; all: every arm x source x mode (DRY: the rehearsal table)")
    p.add_argument("--cap", type=float, default=3.0)
    p.add_argument("--arms", default=",".join(ARMS7B))
    p.add_argument("--runs", type=int, default=3, help="runs of each cell (each cell once a round)")
    a = p.parse_args()
    lib.need_key()
    arms = [x for x in a.arms.split(",") if x]
    if a.plan == "all":
        cells = [(arm, s, m, c) for s in SOURCES for m in MODES for arm in arms
                 for c in (("L3",) if s == "langfuse" else ("K1", "K3") if m == "nocode" else ("K1",))]
    else:
        cells = [c for c in REAL if c[0] in arms]
    stage2.patch_models()
    stage2.watch_requests()
    ledger = lib.Ledger("stage7b", a.cap, a.out)
    docker = None
    skipped: list[list[Any]] = []
    with tempfile.TemporaryDirectory(prefix="haiku-s7b-") as tmp:
        for arm, src, mode, case in [c for _ in range(a.runs) for c in cells]:
            why = impossible(arm, src, mode, case)
            if why is None and mode == "docker":
                if docker is None:
                    from trellis.harness.sandbox import docker_answers

                    docker = docker_answers()
                    if docker:
                        broken = await docker_preflight(Path(tmp))
                        print(f"docker pre-flight: {broken or 'working'}", flush=True)
                        docker = broken or True
                if not docker:
                    why = "no Docker daemon on this machine (the runner has one)"
                elif docker is not True:
                    why = f"the harness's Docker sandbox is not working: {docker}"
            if why is not None:
                if [arm, src, mode, case, why] not in skipped:
                    skipped.append([arm, src, mode, case, why])
                continue
            if ledger.stopped or not ledger.may_start():
                break
            await one_run(ledger, arm, src, mode, case, Path(tmp))
    cells_run: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in ledger.records:
        cells_run.setdefault((r["adapter"], r["source"], r["mode"], r["case"]), []).append(r)
    rows = []
    for (arm, src, mode, case), rs in cells_run.items():
        verdicts = sorted({k.split(":")[-1] for r in rs for k in r if k.split(":")[-1] in stage7.PASS})
        true = [f"{v} {sum(1 for r in rs if any(r[k] is True for k in r if k.split(':')[-1] == v))}/{len(rs)}"
                for v in verdicts]  # fmt: skip
        rows.append([arm, src, mode, case, f"{sum(1 for r in rs if not r['failure'])}/{len(rs)} pass",
                     ", ".join(true)[:200],
                     "; ".join(sorted({r["failure"][:120] for r in rs if r["failure"]}))[:200] or "-",
                     "; ".join(sorted({f"{r['combine_served']} / file {r['combine_winner']}" for r in rs
                                       if "combine_served" in r})) or "-",
                     sum(len(r.get("left_on_host") or []) for r in rs), f"{sum(r['usd'] for r in rs):.4f}"])  # fmt: skip
    rows += [[*s[:4], "not possible", "-", s[4], "-", "-", "-"] for s in skipped]
    ledger.report(
        "Stage 7b: one skill folder from every source, run in every place commands run"
        + (" [DRY: scripted models]" if lib.dry() else ""),
        ["arm", "source", "mode", "case", "full passes n/N", "each verdict true n/N", "failures", "combine: skill served / file delivered",
         "left on host", "usd"],
        rows,
        ["Sources: bifrost and langfuse are doubles of their clients (the repository's own "
         "FakeRepo shape; a fake Langfuse client); bucket is an fsspec memory:// store behind "
         "docs/skills.md's SkillSource; remote is tests/support/remote_sandbox.py's double; docker "
         "is the harness's Docker provider (python:3.12-slim).",
         "combine: both sources hold regional-sales-review; the second's names its file "
         "regional-sales-review-b.html. 'served' is the SKILL.md text the model's calls returned; "
         "'file' is what it delivered (DRY: the scripted plan names the file, so only 'served' counts).",
         "A Langfuse skill carries its text only (no scripts, references or examples).",
         "left on host: files of the skill or its data written outside the run's work folder "
         "during the run (stage7b.jsonl: left_on_host).",
         f"How each arm took the skills: {'; '.join(f'{n}: {kit.MECHANISM[n]}' for n in arms)}."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
