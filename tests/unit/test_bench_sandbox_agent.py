"""The OpenAI arm built as the SDK's ``SandboxAgent`` (``complex.SANDBOX_AGENT``): what it is
given, what it refuses, and a free scripted run on the SDK's Unix-local client — a file its
shell writes to ``outputs/`` delivered, its shell governed (the run's hooks, the journal), a
skill loaded by the SDK's own ``Skills`` capability read whole."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import run as runner
from benchmark.cost import tables
from trellis import Settings
from trellis.harness.runtime import current


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: Settings()))


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cx.SANDBOX_CLIENT_ENV, "unix-local")


class Served:
    """A scripted model as the arm's endpoint names one (never called here)."""

    url = "http://127.0.0.1:9/v1"


def built(**kw: Any) -> tuple[Any, dict[str, Any]]:
    return cx.target_of(
        Served(), "thread", None, 12, adapter="openai", variant=cx.SANDBOX_AGENT, tools=[], **kw
    )


def test_it_is_a_sandbox_agent_with_the_sdks_capabilities_its_route_serves(local: None) -> None:
    from agents.sandbox import SandboxAgent
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    agent, options = built()
    assert isinstance(agent, SandboxAgent)
    assert [c.type for c in agent.capabilities] == ["shell"]  # no Responses-only one
    assert isinstance(
        options["framework_options"]["run_config"].sandbox.client, UnixLocalSandboxClient
    )
    skilled, _ = built(skills=tables.skills_of(cx.cases()[0].skills or (("s", "d", "body"),)))
    assert [c.type for c in skilled.capabilities] == ["shell", "skills"]


def test_it_is_refused_on_another_adapter_a_live_unisolated_run_and_no_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import docker
    from docker.errors import DockerException

    with pytest.raises(SystemExit, match="the openai adapter's"):
        cx.target_of("m", "thread", None, 12, adapter="react", variant=cx.SANDBOX_AGENT, tools=[])
    monkeypatch.setenv(cx.SANDBOX_CLIENT_ENV, "unix-local")
    with pytest.raises(SystemExit, match="scripted run only"):
        cx.sandbox_client(scripted=False)
    monkeypatch.setenv(cx.SANDBOX_CLIENT_ENV, "podman")
    with pytest.raises(SystemExit, match="docker or unix-local"):
        cx.sandbox_client(scripted=True)
    monkeypatch.delenv(cx.SANDBOX_CLIENT_ENV)

    def down() -> Any:
        raise DockerException("Error while fetching server API version")

    monkeypatch.setattr(docker, "from_env", down)
    with pytest.raises(SystemExit, match="needs a Docker daemon: Error while fetching"):
        cx.sandbox_client(scripted=True)


def test_a_daemon_that_answers_gives_the_sdks_docker_client_on_the_rounds_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import docker
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    class Daemon:
        pinged = 0

        def ping(self) -> bool:
            Daemon.pinged += 1
            return True

    monkeypatch.delenv(cx.SANDBOX_CLIENT_ENV, raising=False)
    monkeypatch.setattr(docker, "from_env", Daemon)
    client, options = cx.sandbox_client(scripted=False)  # a live run: Docker, never unix-local
    assert isinstance(client, DockerSandboxClient) and isinstance(
        options, DockerSandboxClientOptions
    )
    assert options.image == cx.SANDBOX_IMAGE and Daemon.pinged == 1


SAVE = "mkdir -p outputs && printf 'store,units\\nS01,40\\n' > outputs/report.csv"


class Journaled(cx.Hooks):
    """Each later call's view of the run's journal: the calls it holds by then."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    async def after_tool(self, call: Any, outcome: Any) -> Any:
        run = current()
        assert run is not None
        self.seen.append([c.tool for c, _ in run.replay.journal.trajectory])
        return outcome


async def ran(case: cx.Case) -> dict[str, Any]:
    h = runner.harness()
    try:
        row, _ = await cx.run_case(
            h, case, model=cx.scripted_model(case, coding=True), history="thread", window=None,
            max_steps=12, run_seconds=120, spend=cx.Spend(None, None), tag="box",
            adapter="openai", variant=cx.SANDBOX_AGENT,
        )  # fmt: skip
    finally:
        await h.aclose()
        await cx.scripted_detached()
    return row


async def test_a_file_its_shell_writes_to_outputs_is_delivered_and_the_shell_governed(
    offline: None, local: None
) -> None:
    hook = Journaled()
    turn = cx.Turn(
        "Save the units per store as a CSV for me.",
        calls=((("exec_command", {"cmd": SAVE}),), (("find_sku", {"query": "merino"}),)),
        reply="Saved report.csv.",
    )
    case = cx.Case("box-01", "cando", 1, (turn,), coding=True, hooks=lambda: [hook])
    (got,) = (await ran(case))["turns"]
    assert got["status"] == "SUCCESS", got["error"]
    assert got["files"] == {"report.csv": len("store,units\nS01,40\n")}
    assert [(c["tool"], c["status"]) for c in got["calls"]] == [
        ("exec_command", "ok"), ("find_sku", "ok"),
    ]  # fmt: skip
    assert hook.seen == [[], ["exec_command"]]  # journaled as the harness's own calls are


async def test_a_skill_the_sdks_skills_capability_loads_is_read_whole(
    offline: None, local: None
) -> None:
    case = next(c for c in cx.cases() if c.id == "tables-02")
    name = case.skills[0][0]
    first = dataclasses.replace(case.turns[0], calls=(
        (("load_skill", {"skill_name": name}),),
        (("exec_command", {"cmd": f"cat .agents/{name}/SKILL.md"}),),
        *case.turns[0].calls,
    ))  # fmt: skip
    (got,) = (await ran(dataclasses.replace(case, turns=(first,))))["turns"]
    assert got["status"] == "SUCCESS" and got["score"]["correct"] is True, got["error"]
    harness = got["score"]["harness"]
    assert (harness["skill_read"], harness["skill_delivered"]) == (True, "held"), harness
    assert harness["results"] == "held" and harness["reply_unaltered"] == tables.NOT_SEEN


async def test_the_skills_suite_runs_it_its_skill_loaded_by_the_sdks_own_capability(
    offline: None, local: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmark.cost import skills as b
    from tests.support.chat_model import ScriptedChatModel

    monkeypatch.setattr(b.Settings, "from_env", classmethod(lambda cls: Settings()))
    case = next(c for c in b.cases() if c.id == "pick-named")
    grade, score = b.grade("SUP-07")
    model = ScriptedChatModel(turns=[
        ("load_skill", {"skill_name": "supplier-scorecard"}),
        ("supplier_info", {"supplier": "SUP-07"}),
        f"GRADE SUP-07 {grade} {score:.4f}",
    ], spends=(1000, 50))  # fmt: skip
    try:
        row = await b.run_case(case, model, "box", adapter="openai", variant=cx.SANDBOX_AGENT)
    finally:
        await cx.scripted_detached()
    assert row["passed"], row["problems"]
    assert row["read"] == [[["supplier-scorecard", None]]]


def test_a_deliverables_case_in_the_run_folder_takes_the_unix_local_client_live_too(
    local: None,
) -> None:
    """``Case.shell`` ``local`` (the deliverables' "no sandbox") is the SDK's Unix-local client
    on a live run as well; with no case shell a live run on it is still refused."""
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    client, options = cx.sandbox_client(scripted=False, shell="local")
    assert isinstance(client, UnixLocalSandboxClient) and options is None
    with pytest.raises(SystemExit, match="for a scripted run only"):
        cx.sandbox_client(scripted=False)
