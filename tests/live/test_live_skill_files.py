"""A skill's script run in a real Docker sandbox, with a scripted model (no model spend): the skill
the model read is in the container at ``/skills/<name>/`` (``SandboxSource.with_skills``), the
folder ``load_skill`` and Deep Agents' listing name, and its script reads the data file beside
it there; a sandboxed Kimi's skill is written into the container at the path its ``Skill``
tool gives (``Sandboxed._skills_named``). Skipped without the daemon or the adapter's program."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import ToolMessage

from tests.live.conftest import needs_docker
from tests.support.kimi import KIMI_BIN, PlannedEndpoint, detached, kimi_target, text_of
from tests.support.skill_files import FORMAT, RUN, SKILL, TOTAL, ToldChatModel, skill_folder, told
from trellis import Harness, ReAct, Settings, deep_agent
from trellis import skills as sk
from trellis.contracts import RunStatus
from trellis.harness.sandbox import DockerSandbox, sandbox

pytestmark = [pytest.mark.live, needs_docker]


def results(model: ToldChatModel) -> list[str]:
    return [str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage)]


async def test_react_runs_a_skills_script_in_a_docker_sandbox(tmp_path: Path) -> None:
    model = ToldChatModel(
        turns=[
            ("load_skill", {"name": "report"}),
            ("execute", {"command": f"cat {SKILL}/references/format.md; {RUN}"}),
            "done",
        ]
    )
    async with Harness(config=Settings(files_url=(tmp_path / "f").as_uri()), memory=False) as h:
        skills = sk.directory(skill_folder(tmp_path))
        target = ReAct("Work.", model, backend=sandbox(DockerSandbox()), skills=skills)
        agent = h.wrap(target, id="react-docker-skill")
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    ran = results(model)[-1]
    assert FORMAT in ran and TOTAL in ran, ran


async def test_a_deep_agent_runs_a_skills_script_in_a_docker_sandbox(tmp_path: Path) -> None:
    from deepagents import create_deep_agent

    model = ToldChatModel(
        turns=[
            ("read_file", {"file_path": f"{SKILL}/SKILL.md"}),
            ("execute", {"command": f"cat {SKILL}/references/format.md; {RUN}"}),
            "done",
        ]
    )
    async with Harness(config=Settings(files_url=(tmp_path / "f").as_uri()), memory=False) as h:
        skills = sk.directory(skill_folder(tmp_path))
        graph = create_deep_agent(
            model=model, **deep_agent(sandbox(DockerSandbox()), skills=skills)
        )
        agent = h.wrap(graph, id="deep-docker-skill")
        done = await agent.run("total the sales", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    ran = results(model)[-1]
    assert FORMAT in ran and TOTAL in ran, ran


@pytest.mark.skipif(KIMI_BIN is None, reason="the kimi program is not installed")
async def test_a_sandboxed_kimi_runs_a_skills_script_in_a_docker_sandbox(tmp_path: Path) -> None:
    def turns(body: dict[str, Any]) -> Any:
        tools = [m for m in body["messages"] if m.get("role") == "tool"]
        if not tools:
            return ("Skill", {"skill": "report"})
        if len(tools) == 1:
            at = next(i for i, m in enumerate(body["messages"]) if m.get("role") == "tool")
            # Kimi's answer and the ``<skill-loaded ... dir="<its folder>">`` it puts after it
            folder = told("\n".join(text_of(m.get("content")) for m in body["messages"][at:]))
            run = f"cat {folder}/references/format.md; {RUN.replace(SKILL, folder)}"
            return ("Bash", {"command": run})
        return f"said: {text_of(tools[-1].get('content'))}"

    async with PlannedEndpoint(turns=turns).serving() as endpoint:
        skills = sk.directory(skill_folder(tmp_path))
        target = kimi_target(endpoint, tmp_path, sandbox=sandbox(DockerSandbox()), skills=skills)
        settings = Settings(host_execution="allow", files_url=(tmp_path / "f").as_uri())
        async with Harness(config=settings, memory=False) as h:
            agent = h.wrap(target, id="kimi-docker-skill")
            done = await agent.run("total the sales", user="u1")
        await detached()
    assert done.status is RunStatus.SUCCESS, done.error
    assert FORMAT in str(done.answer) and TOTAL in str(done.answer), done.answer
