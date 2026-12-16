"""Model-free repro (no paid call): an OpenAI SandboxAgent given skills.openai(src) whose
listing is past skills.LISTING_CHARS: what tools does the model get offered on its first call,
and which load_skill runs when the model calls one by the harness's argument name?"""
from __future__ import annotations

import pytest

from tests.conftest import *  # noqa: F401,F403 - the harness fixture and its autouse ones
from tests.integration.test_skills_given_once import QUESTION, thousands
from tests.support.arm import declaring
from tests.support.planned import PlannedModel
from trellis import Harness, skills
from trellis.contracts import RunStatus
from trellis.harness.skills import combine


@pytest.mark.host_execution
async def test_sdk_load_skill_of_an_unlisted_one(harness: Harness) -> None:
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    model = PlannedModel([("load_skill", {"skill_name": "wire-dispute"}), ("exec_command", {"cmd": "cat .agents/wire-dispute/SKILL.md"})])
    target = SandboxAgent(
        name="box", instructions="Work.", model=model,
        capabilities=[Shell(), skills.openai(combine(thousands()))],
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    agent = declaring(harness, exec_command="read").wrap(
        target, id="oai-two", framework_options={"run_config": config}
    )
    result = await agent.run(QUESTION, user="ada")
    names = model.tools[0]
    print("\nOFFERED on call 1:", names)
    print("load_skill count:", names.count("load_skill"))
    print("descriptions:", {k: v[:120] for k, v in model.described[0].items() if "skill" in k})
    print("body read:", "Open a dispute ticket." in str(result.answer)); print("status:", result.status, "| answer head:", str(result.answer)[:300], "| error:", result.error)
    system = model.system[0] or ""
    print("SDK listing lines:", system.count("- skill-"), "| REST note:", "More skills than" in system,
          "| SDK lazy text:", "Call `load_skill` with a single skill name" in system)
