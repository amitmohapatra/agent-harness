"""Skill sources in harness runs, given once (``Harness(skills=)``, ``h.wrap(skills=)``): ``ReAct``
and a Deep Agent (``list_skills``/``load_skill``, with a sandbox too, and for their helpers),
Claude (a local plugin written per run), the OpenAI Agents SDK (its ``Skills`` capability) and
a function. Per run: the run's scope, the versions pinned in its journal (a resume uses them
after an edit), an edit from the next run, a deleted skill and a source that is down failing
soft, two tenants and two users apart."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent

from tests.support.adapters import BUILDERS
from tests.support.arm import arm, declaring
from tests.support.chat_model import ScriptedChatModel
from tests.support.memory import FakeMemoryService
from tests.support.planned import PlannedModel
from tests.support.sandbox import FakeSandboxes
from tests.support.skills import SkillStore, kept_apart
from trellis import Harness, ReAct, Runtime, Settings, deep_agent, middleware, sandbox, tool
from trellis.contracts import RunEventType, RunStatus
from trellis.harness.adapters import convert
from trellis.harness.skills import UNAVAILABLE, SkillTools, combine
from trellis.harness.tools.sources import as_source

LOAD = ("load_skill", {"name": "sql-review"})


def store_with(body: str = "Check every JOIN.", **kwargs: Any) -> SkillStore:
    store = SkillStore()
    store.put("sql-review", body, description="Reviews SQL.", **kwargs)
    return store


def read_skill() -> ScriptedChatModel:
    """A model that loads the skill with ``load_skill``, then answers."""
    return ScriptedChatModel(turns=[LOAD, "read"])


def tool_said(model: ScriptedChatModel) -> str:
    """What the model was told by the tool calls it made, all of it."""
    return "\n".join(
        str(m.content) for call in model.seen for m in call if type(m).__name__ == "ToolMessage"
    )


def first_said(model: ScriptedChatModel, call: int = 0) -> str:
    """Everything one model call was sent."""
    return "\n".join(str(m.content) for m in model.seen[call])


def events_of(events: list[Any], name: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.type is RunEventType.CUSTOM and e.data.get("name") == name]


def warnings_of(events: list[Any]) -> list[str]:
    return [
        str(e.data.get("message"))
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("code") == UNAVAILABLE
    ]


# --------------------------------------------------------------------------- ReAct
async def test_react_is_told_and_loads_a_skill_given_on_wrap(harness: Harness) -> None:
    store = store_with()
    model = read_skill()
    agent = harness.wrap(ReAct("You review SQL.", model), id="reviewer", skills=combine(store))
    events = [e async for e in agent.stream("review this", user="ada")]
    assert events[-1].data.get("result") == "read"
    said = tool_said(model)
    assert "Check every JOIN." in said and 'description: "Reviews SQL."' in said
    assert "- sql-review: Reviews SQL." in first_said(model)  # told before its first call
    assert [e.get("versions") for e in events_of(events, "skills")] == [{"sql-review": "t1"}]


async def test_an_edit_applies_from_the_next_run_and_a_resume_keeps_the_pinned_version(
    harness: Harness,
) -> None:
    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text."""
        return f"published {text}"

    store = store_with("Version one.")
    model = ScriptedChatModel(turns=[LOAD, ("publish", {"text": "x"}), LOAD, "done"])
    agent = harness.wrap(ReAct("s", model, tools=[publish]), id="pinned", skills=combine(store))
    paused = await agent.run("go", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    store.put("sql-review", "Version two.")  # edited while the run waits
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.answer == "done", done.error
    said = tool_said(model)
    assert said.count("Version one.") >= 2 and "Version two." not in said  # the run's version
    model.turns = [LOAD, "again"]
    model.seen.clear()
    assert (await agent.run("go", user="ada")).answer == "again"
    assert "Version two." in tool_said(model)  # the next run reads the edit


async def test_a_skill_deleted_mid_run_fails_soft_and_is_gone_from_the_next(
    harness: Harness,
) -> None:
    store = store_with()
    store.put("tone", "Be brief.", description="How we write.")
    model = ScriptedChatModel(turns=[("list_skills", {}), LOAD, "soft"])
    agent = harness.wrap(ReAct("s", model), id="deleted", skills=combine(store))

    original = store.load

    async def load_after_delete(name: str, version: str, scope: Any) -> Any:
        store.kept.pop(("sql-review", "tenant", "default"), None)
        return await original(name, version, scope)

    store.load = load_after_delete  # type: ignore[method-assign]
    events = [e async for e in agent.stream("go", user="ada")]
    assert events[-1].data.get("result") == "soft"  # the run went on
    assert any("sql-review" in w and "cannot be read" in w for w in warnings_of(events))
    assert "cannot be read" in tool_said(model)  # the model read why
    store.load = original  # type: ignore[method-assign]
    model.turns = [("list_skills", {}), "listed"]
    model.seen.clear()
    assert (await agent.run("go", user="ada")).answer == "listed"
    listing = tool_said(model)
    assert "tone" in listing and "sql-review" not in listing


async def test_a_source_that_is_down_stands_at_its_last_listing_and_never_fails_a_run(
    harness: Harness,
) -> None:
    store = store_with()
    model = read_skill()
    agent = harness.wrap(ReAct("s", model), id="down", skills=combine(store))
    assert (await agent.run("go", user="ada")).answer == "read"
    store.down = True
    model.turns, model.seen = [("list_skills", {}), "still"], []
    events = [e async for e in agent.stream("go", user="ada")]
    assert events[-1].data.get("result") == "still"
    assert "sql-review" in tool_said(model)  # the last listing stands
    assert any("could not be read" in w and "last listing stands" in w for w in warnings_of(events))
    never = SkillStore("never")
    never.down = True
    plain = ScriptedChatModel(turns=["ok"])
    fresh = harness.wrap(ReAct("s", plain), id="never", skills=never)
    assert (await fresh.run("go", user="ada")).answer == "ok"  # nothing listed, no failure
    assert "## Skills" not in first_said(plain)


async def test_two_tenants_and_two_users_each_get_their_own(
    memory_service: FakeMemoryService,
) -> None:
    memory_service.tenant = None  # a platform key: each run names its tenant
    harness = Harness(config=Settings(), memory=memory_service.client())

    async def seen(store: SkillStore, tenant: str, user: str) -> str:
        model = read_skill()
        agent = harness.wrap(ReAct("s", model), id=f"r-{tenant}-{user}", skills=combine(store))
        result = await agent.run("go", user=user, tenant=tenant)
        assert result.answer == "read", result.error
        return tool_said(model)

    await kept_apart(seen)
    await harness.aclose()


async def test_reacts_general_purpose_helper_lists_and_loads_the_runs_skills(
    harness: Harness,
) -> None:
    """Handed a task, ``ReAct``'s general-purpose helper has the run's skill tools: it lists
    the skills and loads one. A helper of a run without skills has none."""
    model = ScriptedChatModel(
        turns=[
            ("task", {"description": "review the query", "subagent_type": "general-purpose"}),
            ("list_skills", {}),
            LOAD,
            "reviewed",
            "done",
        ]
    )
    agent = harness.wrap(ReAct("s", model), id="helped", skills=combine(store_with()))
    result = await agent.run("go", user="ada")
    assert result.answer == "done", result.error
    said = tool_said(model)
    assert "- sql-review: Reviews SQL." in said and "Check every JOIN." in said
    plain = ScriptedChatModel(
        turns=[("task", {"description": "x", "subagent_type": "general-purpose"}), "ok", "done"]
    )
    alone = harness.wrap(ReAct("s", plain, backend=sandbox(FakeSandboxes())), id="plain")
    assert (await alone.run("go", user="ada")).answer == "done"
    assert "Reviews SQL." not in first_said(plain, 1)


async def test_react_with_a_sandbox_and_skills_works_in_both(harness: Harness) -> None:
    provider = FakeSandboxes()
    model = ScriptedChatModel(turns=[LOAD, ("execute", {"command": "echo ran"}), "both"])
    target = ReAct("s", model, backend=sandbox(provider))
    agent = harness.wrap(target, id="both", skills=combine(store_with()))
    result = await agent.run("go", user="ada")
    assert result.answer == "both", result.error
    assert "Check every JOIN." in tool_said(model) and provider.commands == ["echo ran"]


async def test_with_hundreds_of_skills_react_is_told_every_name_and_capped_descriptions(
    harness: Harness,
) -> None:
    """On the one route ``ReAct`` is told every skill's name but descriptions only up to the
    listing's cap: not every description in its instructions (44k characters for 301), nor a
    load of each per run."""
    store = SkillStore()
    for n in range(300):
        store.put(f"skill-{n:03d}", "x", description=f"Handles case {n} of the ledger rules.")
    model = ScriptedChatModel(turns=["ok"])
    agent = harness.wrap(ReAct("You work.", model), id="many", skills=combine(store))
    assert (await agent.run("go", user="ada")).status is RunStatus.SUCCESS
    said = first_said(model)
    assert len(said) < 12_000 and said.count("- skill-") < 300 and store.loads == []
    assert all(f"skill-{n:03d}" in said for n in range(300))  # every one, by name


# --------------------------------------------------------------------------- Deep Agents
async def test_a_deep_agent_of_your_own_takes_a_sandbox_and_the_harnesss_skills() -> None:
    provider = FakeSandboxes()
    model = ScriptedChatModel(turns=[LOAD, ("execute", {"command": "echo ran"}), "both"])
    async with Harness(skills=combine(store_with())) as h:
        graph = create_deep_agent(
            model=model, tools=await h.harness_tools(), **sandbox(provider).deep_agent()
        )
        result = await h.wrap(graph, id="deep").run("go", user="ada")
    assert result.answer == "both", result.error
    assert "Check every JOIN." in tool_said(model) and provider.commands == ["echo ran"]


@pytest.mark.usefixtures(
    "writes_unasked"
)  # not about the write's approval (it asks: test_approval_rule)
async def test_a_sandboxs_files_are_governed_beside_the_skill_tools() -> None:
    """SEC: a sandbox and the run's skills on a Deep Agent of your own. A skill loaded is a
    call of the run — recorded, a read, never asked; a file written to the sandbox is a write
    of the run, governed and recorded, as on the sandbox alone."""
    provider = FakeSandboxes()
    model = ScriptedChatModel(
        turns=[
            LOAD,
            ("write_file", {"file_path": "/work/out.md", "content": "made"}),
            ("execute", {"command": "echo ran"}),
            "both",
        ]
    )
    async with Harness(skills=combine(store_with())) as h:
        graph = create_deep_agent(
            model=model, tools=await h.harness_tools(), **sandbox(provider).deep_agent()
        )
        events = [e async for e in h.wrap(graph, id="deep").stream("go", user="ada")]
    assert events[-1].data["result"] == "both"
    ended = [
        (e.data["tool"], e.data["status"])
        for e in events
        if e.type is RunEventType.TOOL_CALL_RESULT
    ]
    assert ended == [("load_skill", "ok"), ("write_file", "ok"), ("execute", "ok")]
    assert "Check every JOIN." in tool_said(model)


@pytest.mark.parametrize("built", ["react", "deep-agent"])
async def test_loading_a_skill_is_a_recorded_read_of_the_run_never_asked(
    memory_service: FakeMemoryService, built: str
) -> None:
    """SKILL-REC-1. ``load_skill`` (``ReAct``, a Deep Agent binding the harness's tools) is an
    action of the run: on its stream under its run, at a time, of its user, and in memory's
    record of its tool calls — governed as a read, so a governance that asks before every
    write asks nothing. A file written to the graph's own state is recorded once too, as the
    framework ran it: never governed, nothing asked."""
    model = ScriptedChatModel(
        turns=[LOAD, ("write_file", {"file_path": "/notes.md", "content": "draft"}), "read"]
    )
    src = combine(store_with(owner="acme"))  # the tenant memory's key names
    async with Harness(config=Settings(), memory=memory_service.client(), skills=src) as h:
        target = (
            ReAct("s", model, backend=None, memory_files=["/AGENTS.md"])
            if built == "react"
            else create_deep_agent(model=model, tools=await h.harness_tools())
        )
        agent = h.wrap(target, id=f"skill-read-{built}")
        events = [e async for e in agent.stream("review my SQL", user="ada", thread="t1")]
        finished = events[-1]
        assert finished.data["result"] == "read", finished.data
        assert not [e for e in events if e.type is RunEventType.INTERRUPT]
        ended = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
        assert [(e.data["tool"], e.data["status"]) for e in ended] == [
            ("load_skill", "ok"),
            ("write_file", "ok"),
        ]
        read = ended[0]
        assert read.run_id == finished.run_id and read.timestamp is not None
        record = await h.runs.get(finished.run_id)
        assert record is not None and record.user_id == "ada"
        await h.writes.drain()
    recorded = [c.body for c in memory_service.named("record_tool")]
    assert [b["tool"] for b in recorded] == ["load_skill", "write_file"]
    assert "Check every JOIN." in tool_said(model)


# --------------------------------------------------------------------------- Claude
@pytest.mark.host_execution
async def test_claude_reads_the_runs_skills_as_a_local_plugin_written_for_the_run(
    harness: Harness, tmp_path: Path
) -> None:
    store = store_with(files={"rules.md": "No SELECT *."})
    store.put("gone", "x", description="Gone by the time it is written.")
    original = store.load

    async def load(name: str, version: str, scope: Any) -> Any:
        if name == "gone":  # pinned, then gone from the store: left out of the plugin
            raise LookupError("deleted")
        return await original(name, version, scope)

    store.load = load  # type: ignore[method-assign]
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [])
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    agent = harness.wrap(options, id="claude", skills=combine(store))
    result = await agent.run("go", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    [(folder, files)] = json.loads(await asyncio.to_thread(record.read_text))["plugins"].items()
    assert json.loads(files[".claude-plugin/plugin.json"])["name"] == "trellis"
    assert "Check every JOIN." in files["skills/sql-review/SKILL.md"]
    assert files["skills/sql-review/rules.md"] == "No SELECT *."
    assert not any(p.startswith("skills/gone/") for p in files)
    assert not await asyncio.to_thread(Path(folder).exists)  # removed when the query ended
    assert agent.target.skills == "all" and options.skills is None  # yours, as you built it


@pytest.mark.host_execution
async def test_a_resumed_claude_run_finds_its_skills_where_they_were(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude's session holds the paths of the skill files it was shown; a run resumed after a
    pause continues that session, so its plugin is written where it was (and removed again)."""

    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text."""
        return f"published {text}"

    src = combine(store_with(files={"rules.md": "No SELECT *."}))
    plan = [("publish", {"text": "x"})]
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, plan)
    record = Path(options.env["FAKE_CLAUDE_RECORD"])

    def started() -> dict[str, dict[str, str]]:
        return json.loads(record.read_text())["plugins"]

    agent = arm(harness.wrap(options, id="claude-resumed", skills=src), [publish])
    paused = await agent.run("go", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    [first] = await asyncio.to_thread(started)
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS, done.error
    [(again, files)] = (await asyncio.to_thread(started)).items()
    assert again == first  # the same folder for each query of the run
    assert files["skills/sql-review/rules.md"] == "No SELECT *."
    assert not await asyncio.to_thread(Path(again).exists)  # removed when the query ended
    other = await agent.run("go", user="ada")  # another run: a folder of its own
    assert other.status is RunStatus.PAUSED and list(await asyncio.to_thread(started)) != [first]


@pytest.mark.host_execution
async def test_a_claude_run_resumed_after_an_edit_is_shown_the_version_it_started_with(
    harness: Harness, tmp_path: Path
) -> None:
    """A skill edited while the run waits for a person: the resumed query's plugin holds the
    version the run pinned at its start, as a ReAct run's load_skill reads it."""

    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text."""
        return f"published {text}"

    store = store_with("Version one.")
    options, _ = await BUILDERS["claude_agent_sdk"](
        harness, [], tmp_path, [("publish", {"text": "x"})]
    )
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    agent = arm(harness.wrap(options, id="claude-edited", skills=combine(store)), [publish])
    paused = await agent.run("go", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    store.put("sql-review", "Version two.")  # edited while the run waits
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS, done.error
    [files] = json.loads(await asyncio.to_thread(record.read_text))["plugins"].values()
    assert "Version one." in files["skills/sql-review/SKILL.md"]
    assert "Version two." not in json.dumps(files)


async def test_a_kimi_run_resumed_after_an_edit_reads_the_version_it_started_with(
    harness: Harness, tmp_path: Path
) -> None:
    """A skill edited while the run waits for a person: after the resume, Kimi's Skill tool
    reads the version the run pinned at its start."""

    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text."""
        return f"published {text}"

    seen: list[Any] = []
    plan = [("mcp__trellis__publish", {"text": "x"}), ("Skill", {"skill": "sql-review"})]
    target, _ = await BUILDERS["kimi"](harness, [], tmp_path, plan, seen=seen)
    store = store_with("Version one.")
    agent = arm(harness.wrap(target, id="kimi-edited", skills=combine(store)), [publish])
    paused = await agent.run("go", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    store.put("sql-review", "Version two.")  # edited while the run waits
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.status is RunStatus.SUCCESS, done.error
    said = seen[0].said()
    assert "Version one." in said and "Version two." not in said


@pytest.mark.host_execution
async def test_claudes_plugin_holds_each_tenants_and_users_own_skills(
    memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """SEC: the plugin written for a Claude run holds the skills of that run's tenant and user."""
    memory_service.tenant = None  # a platform key: each run names its tenant
    harness = Harness(config=Settings(), memory=memory_service.client())

    async def seen(store: SkillStore, tenant: str, user: str) -> str:
        folder = tmp_path / f"{tenant}-{user}"
        await asyncio.to_thread(folder.mkdir)
        options, _ = await BUILDERS["claude_agent_sdk"](harness, [], folder, [])
        agent = harness.wrap(options, id=f"c-{tenant}-{user}", skills=combine(store))
        result = await agent.run("go", user=user, tenant=tenant)
        assert result.status is RunStatus.SUCCESS, result.error
        record = Path(options.env["FAKE_CLAUDE_RECORD"])
        [files] = json.loads(await asyncio.to_thread(record.read_text))["plugins"].values()
        return files["skills/sql-review/SKILL.md"]

    await kept_apart(seen)
    await harness.aclose()


@pytest.mark.parametrize(
    ("closed", "said"),
    [
        ({"tools": ["Read"]}, "tools (Read) leave out 'Skill'"),
        ({"tools": []}, "tools (none) leave out 'Skill'"),
        ({"disallowed_tools": ["Skill"]}, "disallowed_tools name 'Skill'"),
    ],
    ids=["tools-without-it", "no-tools", "disallowed"],
)
async def test_claude_options_without_the_skills_slot_are_refused_the_runs_skills(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, closed: dict[str, Any], said: str
) -> None:
    """Claude Code lists and loads skills with its ``Skill`` tool alone: options that leave it
    out (``tools``) or disallow it would have the run's skills reach nobody, unsaid. Given on
    ``h.wrap`` they are refused; given to the harness for every agent, this one runs without
    them (logged) — never the skill tools instead."""
    from trellis.contracts import ConfigurationError

    async with Harness(config=Settings(host_execution="allow")) as h:
        options, _ = await BUILDERS["claude_agent_sdk"](h, [], tmp_path, [])
        target = dataclasses.replace(options, **closed)
        with pytest.raises(ConfigurationError, match=re.escape(said)):
            h.wrap(target, id="closed", skills=combine(store_with()))
    async with Harness(config=Settings(host_execution="allow"), skills=combine(store_with())) as h:
        agent = h.wrap(target, id="closed")
        assert agent.skills is None and agent.target.plugins == []
        assert not any(isinstance(s, SkillTools) for s in agent.sources)
    assert any(said in r.getMessage() and "no skills" in r.getMessage() for r in caplog.records)


@pytest.mark.host_execution
async def test_claude_options_that_name_skills_name_the_runs_each_turn_of_one_process(
    harness: Harness, tmp_path: Path
) -> None:
    """Options that name the skills Claude may use name the run's too (``trellis:<name>``);
    a conversation's turns with the same skills stay one process (the same options)."""
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [])
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    target = dataclasses.replace(options, skills=["mine"])
    agent = harness.wrap(target, id="named", skills=combine(store_with()))
    seen = []
    for said in ("go", "again"):
        done = await agent.run(said, user="ada", thread="chat")
        assert done.status is RunStatus.SUCCESS, done.error
        started = json.loads(await asyncio.to_thread(record.read_text))
        seen.append((started["pid"], started["initialize"]["skills"]))
    assert seen[0] == seen[1] and seen[0][1] == ["mine", "trellis:sql-review"], seen
    assert agent.target.skills == ["mine"]  # yours, as you built it


@pytest.mark.host_execution
@pytest.mark.parametrize(
    ("sources", "read"),
    [(None, "user,project,local"), (["project"], "project")],
    ids=["unset-every-source", "named"],
)
async def test_turning_claudes_skills_on_keeps_the_settings_it_reads(
    harness: Harness, tmp_path: Path, sources: list[str] | None, read: str
) -> None:
    """``skills="all"`` (options that name no skills) makes the SDK narrow ``setting_sources``
    left unset to user and project: the CLI is started reading every source it reads without
    skills (the project's ``settings.local.json`` too); sources the options name stay theirs."""
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [])
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    target = dataclasses.replace(options, setting_sources=sources)
    done = await harness.wrap(target, id="sources", skills=combine(store_with())).run(
        "go", user="ada"
    )
    assert done.status is RunStatus.SUCCESS, done.error
    argv = json.loads(await asyncio.to_thread(record.read_text))["argv"]
    assert f"--setting-sources={read}" in argv, argv


# --------------------------------------------------------------------------- OpenAI
@pytest.mark.host_execution
async def test_an_openai_sandbox_agent_loads_a_skill_into_its_sandbox(harness: Harness) -> None:
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Capabilities
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    src = combine(store_with(files={"rules.md": "No SELECT *."}))
    plan = [
        ("load_skill", {"skill_name": "sql-review"}),
        ("exec_command", {"cmd": "cat .agents/sql-review/SKILL.md .agents/sql-review/rules.md"}),
    ]
    target = SandboxAgent(
        name="box",
        instructions="Work.",
        model=PlannedModel(plan),
        capabilities=Capabilities.default(),
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    # the sandbox's own tools are governed as the agent's: their risk said in the catalog
    governed = declaring(harness, load_skill="read", exec_command="read")
    agent = governed.wrap(target, id="oai", framework_options={"run_config": config}, skills=src)
    result = await agent.run("review", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    assert "Check every JOIN." in str(result.answer) and "No SELECT *." in str(result.answer)


@pytest.mark.host_execution
async def test_an_openai_sandbox_agent_reads_why_a_skill_cannot_be_loaded_and_goes_on(
    harness: Harness,
) -> None:
    """A skill deleted once the run pinned it, and a name the run has no skill for: the SDK's
    ``load_skill`` answers the model with why (an error raised there ends the SDK's run), the
    warning is said, and the run goes on to its answer."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    store = store_with()
    original = store.load

    async def load_after_delete(name: str, version: str, scope: Any) -> Any:
        store.kept.pop(("sql-review", "tenant", "default"), None)
        return await original(name, version, scope)

    store.load = load_after_delete  # type: ignore[method-assign]
    model = PlannedModel(
        [("load_skill", {"skill_name": "sql-review"}), ("load_skill", {"skill_name": "nope"})]
    )
    target = SandboxAgent(
        name="box", instructions="Work.", model=model,
        capabilities=[Shell()],
    )  # fmt: skip
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    governed = declaring(harness, load_skill="read")
    agent = governed.wrap(
        target, id="oai-gone", framework_options={"run_config": config}, skills=combine(store)
    )
    events = [e async for e in agent.stream("review", user="ada")]
    assert events[-1].error is None, events[-1].error
    assert "no skill 'nope'" in str(events[-1].data.get("result"))  # the last result it read
    assert any("sql-review" in w and "cannot be read" in w for w in warnings_of(events))
    assert "sql-review cannot be read" in model.said() and "unavailable" in model.said()


@pytest.mark.host_execution
async def test_an_openai_sandbox_agent_loads_each_tenants_and_users_own_skill(
    memory_service: FakeMemoryService,
) -> None:
    """SEC: the SDK's ``load_skill`` puts the skill of the run's tenant and user in its
    sandbox."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    memory_service.tenant = None  # a platform key: each run names its tenant
    harness = declaring(
        # the SDK's Unix-local sandbox runs on this machine: this deployment allows it
        Harness(config=Settings(host_execution="allow"), memory=memory_service.client()),
        load_skill="read",
        exec_command="read",
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))

    async def seen(store: SkillStore, tenant: str, user: str) -> str:
        model = PlannedModel(
            [
                ("load_skill", {"skill_name": "sql-review"}),
                ("exec_command", {"cmd": "cat .agents/sql-review/SKILL.md"}),
            ]
        )
        target = SandboxAgent(
            name="box", instructions="Work.", model=model,
            capabilities=[Shell()],
        )  # fmt: skip
        agent = harness.wrap(
            target,
            id=f"o-{tenant}-{user}",
            framework_options={"run_config": config},
            skills=combine(store),
        )
        result = await agent.run("go", user=user, tenant=tenant)
        assert result.status is RunStatus.SUCCESS, result.error
        return model.said()

    await kept_apart(seen)
    await harness.aclose()


# --------------------------------------------------------------------------- no skills slot
async def test_calls_at_once_pin_the_run_once(harness: Harness) -> None:
    class Slow(SkillStore):
        async def list(self, scope: Any) -> Any:
            await asyncio.sleep(0.01)  # the others ask meanwhile
            return await super().list(scope)

    store = Slow()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL.")
    src = combine(store)

    async def work(input: str, agent: Runtime) -> list[list[str]]:
        found = await asyncio.gather(*(src.pinned() for _ in range(3)))
        return [list(f) for f in found]

    events = [e async for e in harness.wrap(work, id="once").stream("go", user="ada")]
    assert events[-1].data.get("result") == [["sql-review"]] * 3
    assert len(events_of(events, "skills")) == 1 and store.lists == 1


async def test_an_engine_with_no_skills_slot_lists_and_loads_them_as_tools(
    harness: Harness,
) -> None:
    src = combine(store_with(files={"rules.md": "No SELECT *."}))

    async def work(input: str, agent: Runtime) -> list[str]:
        listed = await agent.tools.call("list_skills")
        loaded = await agent.tools.call("load_skill", name="sql-review")
        file = await agent.tools.call("load_skill", name="sql-review", path="rules.md")
        missing = await agent.tools.call("load_skill", name="nope")
        return [listed, loaded, file, missing]

    result = await harness.wrap(work, id="fn", skills=src).run("go", user="ada")
    listed, loaded, file, missing = result.answer
    assert listed == "- sql-review: Reviews SQL."
    assert "Check every JOIN." in loaded and "- rules.md" in loaded
    assert file == "No SELECT *." and "no skill 'nope'" in missing


@pytest.mark.parametrize("framework", ["function", "langgraph", "openai_agents"])
async def test_the_skill_tools_work_where_the_harness_runs_the_tools(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    src = combine(store_with())
    plan = [("load_skill", {"name": "sql-review"})]
    bound = [SkillTools()] if framework == "langgraph" else []  # as h.harness_tools() binds
    target, _ = await BUILDERS[framework](harness, bound, tmp_path, plan)
    agent = harness.wrap(target, id=f"tools-{framework}", skills=src)
    events = [e async for e in agent.stream("go", user="ada")]
    outputs = [str(e.data["output"]) for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert any("Check every JOIN." in o for o in outputs), outputs


@pytest.mark.parametrize("framework", ["langgraph", "middleware", "openai_agents"])
async def test_a_framework_with_no_skills_slot_has_the_skills_before_its_model_from_the_start(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """Deep Agents, Claude, Kimi and the OpenAI sandbox agent list the skills in the model's
    instructions themselves; where there is no slot the harness says them with the run's
    context — the run's own (its scope, pinned) — so a task a skill covers finds it without a
    listing call first."""
    store = store_with()
    store.put("tone", "Be brief.", description="How we write.", level="user", owner="ada")
    store.put("secret", "x", description="Bob's own.", level="user", owner="bob")
    seen: list[Any] = []
    bound = [SkillTools()] if framework == "langgraph" else []  # as h.harness_tools() binds
    target, _ = await BUILDERS[framework](harness, bound, tmp_path, [], seen=seen)
    agent = harness.wrap(target, id=f"told-{framework}", skills=combine(store))
    events = [e async for e in agent.stream("go", user="ada")]
    assert events[-1].error is None, events[-1].error
    said = seen[0].said()
    assert "- sql-review: Reviews SQL." in said and "- tone: How we write." in said
    assert "load_skill(name)" in said and "Bob's own." not in said
    assert [e.get("versions") for e in events_of(events, "skills")] == [
        {"sql-review": "t1", "tone": "u1"}
    ]


# --------------------------------------------------------------------------- Deep Agents' own slot
SKILL = "/skills/sql-review/SKILL.md"


def read_file(path: str = SKILL) -> tuple[str, dict[str, Any]]:
    return ("read_file", {"file_path": path, "limit": 1000})


async def test_a_deep_agent_built_with_deep_agent_lists_and_reads_the_harnesss_skills_its_own_way(
    harness: Harness,
) -> None:
    """Skills given on the harness reach a Deep Agent through Deep Agents' own skills
    mechanism: its listing in the system prompt, ``SKILL.md`` read with ``read_file`` on the
    ``/skills/`` route — never the harness's tools beside it."""
    store = store_with(files={"rules.md": "No SELECT *."})
    store.put("tone", "Be brief.", description="How we write.", enabled=False)  # hidden
    model = ScriptedChatModel(turns=[read_file(), read_file("/skills/sql-review/rules.md"), "read"])
    graph = create_deep_agent(model=model, **deep_agent())
    agent = harness.wrap(graph, id="deep-slot", skills=combine(store))
    events = [e async for e in agent.stream("review my SQL", user="ada")]
    assert events[-1].data.get("result") == "read", events[-1].error
    system = str(model.seen[0][0].content)
    assert "Skills System" in system and "sql-review" in system and "Reviews SQL." in system
    assert "How we write." not in system and "load_skill(name)" not in first_said(model)
    said = tool_said(model)
    assert "Check every JOIN." in said and "No SELECT *." in said
    assert not [s for s in agent.sources if isinstance(s, SkillTools)]
    assert [e.get("versions") for e in events_of(events, "skills")] == [{"sql-review": "t1"}]


async def test_a_deep_agents_task_helper_reads_the_harnesss_skills(harness: Harness) -> None:
    model = ScriptedChatModel(
        turns=[
            ("task", {"description": "review the query", "subagent_type": "general-purpose"}),
            read_file(),
            "reviewed",
            "done",
        ]
    )
    graph = create_deep_agent(model=model, **deep_agent())
    agent = harness.wrap(graph, id="deep-helper", skills=combine(store_with()))
    result = await agent.run("go", user="ada")
    assert result.answer == "done", result.error
    assert "Reviews SQL." in str(model.seen[1][0].content)  # Deep Agents' listing, the helper's
    assert "Check every JOIN." in tool_said(model)


async def test_a_deep_agents_skills_are_each_tenants_and_users_own(
    memory_service: FakeMemoryService,
) -> None:
    memory_service.tenant = None  # a platform key: each run names its tenant
    harness = Harness(config=Settings(), memory=memory_service.client())

    async def seen(store: SkillStore, tenant: str, user: str) -> str:
        model = ScriptedChatModel(turns=[read_file(), "read"])
        graph = create_deep_agent(model=model, **deep_agent())
        agent = harness.wrap(graph, id=f"d-{tenant}-{user}", skills=combine(store))
        result = await agent.run("go", user=user, tenant=tenant)
        assert result.answer == "read", result.error
        return tool_said(model)

    await kept_apart(seen)
    await harness.aclose()


async def test_a_deep_agents_route_keeps_the_pinned_version_after_an_edit(
    harness: Harness,
) -> None:
    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text."""
        return f"published {text}"

    store = store_with("Version one.")
    model = ScriptedChatModel(turns=[read_file(), ("publish", {"text": "x"}), read_file(), "done"])
    graph = create_deep_agent(
        model=model, tools=convert("langchain", await as_source(publish).resolve()), **deep_agent()
    )
    agent = arm(harness.wrap(graph, id="deep-pinned", skills=combine(store)), [publish])
    paused = await agent.run("go", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    store.put("sql-review", "Version two.")
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.answer == "done", done.error
    said = tool_said(model)
    assert said.count("Version one.") >= 2 and "Version two." not in said


async def test_with_hundreds_of_skills_a_deep_agents_listing_is_the_capped_subset(
    harness: Harness,
) -> None:
    """The route lists the run's top skills within the cap — not 300 descriptions (44k
    characters) nor 300 loads — and the run is told the others by name, read from the route."""
    store = SkillStore()
    for n in range(300):
        store.put(f"skill-{n:03d}", "x", description=f"Handles case {n} of the ledger rules.")
    model = ScriptedChatModel(turns=["ok"])
    graph = create_deep_agent(model=model, **deep_agent())
    agent = harness.wrap(graph, id="deep-many", skills=combine(store))
    assert (await agent.run("go", user="ada")).status is RunStatus.SUCCESS
    system = str(model.seen[0][0].content)
    assert system.count("Handles case") < 200 and len(system) < 30_000  # the capped subset
    assert len(store.loads) < 300
    said = first_said(model)
    assert "More skills than your skills listing shows, by name only: " in said
    assert "Read /skills/<name>/SKILL.md of the one a task needs" in said
    assert all(f"skill-{n:03d}" in said for n in range(300))  # every one, by name


async def test_with_hundreds_of_skills_a_deep_agent_with_the_middleware_reads_the_rest_itself(
    harness: Harness,
) -> None:
    """A Deep Agent given the run's tools per call (the harness's ``middleware()``) is told the
    others by name too, read with its own ``read_file`` from the route: the harness's
    ``list_skills`` and ``load_skill`` are not offered beside Deep Agents' own mechanism."""
    store = SkillStore()
    for n in range(300):
        store.put(f"skill-{n:03d}", f"Steps {n}.", description=f"Handles case {n} of the rules.")
    model = ScriptedChatModel(turns=[read_file("/skills/skill-299/SKILL.md"), "read"])
    graph = create_deep_agent(model=model, middleware=middleware(), **deep_agent())
    agent = harness.wrap(graph, id="deep-many-per-call", skills=combine(store))
    result = await agent.run("go", user="ada")
    assert result.answer == "read", result.error
    said = first_said(model)
    assert "Read /skills/<name>/SKILL.md of the one a task needs" in said
    assert all(f"skill-{n:03d}" in said for n in range(300))  # every one, by name
    offered = {name for request in model.requests for name in request.get("tools") or ()}
    assert "read_file" in offered and not offered & {"list_skills", "load_skill"}
    assert "Steps 299." in tool_said(model)  # the last one, read through the route


async def test_a_deep_agent_built_without_the_route_takes_the_skill_tools_or_is_refused(
    harness: Harness,
) -> None:
    """A Deep Agent built with none of the harness's build arguments has no skills slot to
    fill: bound with ``h.harness_tools()`` it gets the skill tools, told once; bound with
    neither, skills given on ``h.wrap`` are refused."""
    from trellis.contracts import ConfigurationError

    bare = create_deep_agent(model=ScriptedChatModel(turns=["ok"]))
    with pytest.raises(ConfigurationError, match="deep_agent"):
        harness.wrap(bare, id="deep-bare", skills=combine(store_with()))
    model = ScriptedChatModel(turns=[LOAD, "read"])
    async with Harness(skills=combine(store_with())) as h:
        graph = create_deep_agent(model=model, tools=await h.harness_tools())
        assert (await h.wrap(graph, id="deep-tools").run("go", user="ada")).answer == "read"
    said = first_said(model)
    assert said.count("- sql-review: Reviews SQL.") == 1 and "Skills System" not in said
    assert "Check every JOIN." in tool_said(model)


async def test_a_deep_agent_with_the_route_and_no_skills_in_the_run_lists_none(
    harness: Harness,
) -> None:
    """What Deep Agents itself says of an empty source: no skill, no read of any store."""
    model = ScriptedChatModel(turns=["ok"])
    graph = create_deep_agent(model=model, **deep_agent())
    assert (await harness.wrap(graph, id="deep-none").run("go", user="ada")).answer == "ok"
    system = str(model.seen[0][0].content)
    assert "No skills available yet" in system and "## Skills\n" not in first_said(model)


async def test_the_skills_route_serves_the_runs_skills_read_only_and_searchable(
    harness: Harness,
) -> None:
    """``deep_agent()``'s ``/skills/`` route, read in a run: the run's skills as files, a skill
    deleted once pinned left out, every write refused; asynchronous only; with a sandbox, the
    sandbox the composite's default."""
    from deepagents.backends import CompositeBackend

    from trellis.contracts import ConfigurationError, ToolError
    from trellis.harness import skills as module
    from trellis.harness.sandbox.backend import SandboxBackend

    store = SkillStore()
    store.put("tone", "Be brief.", files={"words.md": "short"})
    store.put("gone", "x")
    seen: dict[str, Any] = {}

    async def work(input: str, agent: Runtime) -> str:
        backend = module.SkillsBackend()
        root = await backend.als("/")
        seen["root"] = sorted(e["path"] for e in root.entries)
        inner = await backend.als("/tone/")
        seen["inner"] = sorted(e["path"] for e in inner.entries)
        seen["read"] = (await backend.aread("/tone/words.md")).file_data["content"]
        found, missing = await backend.adownload_files(["/tone/SKILL.md", "/nope/SKILL.md"])
        seen["download"] = (b"Be brief." in found.content, missing.error)
        store.delete("gone")  # pinned, then gone: left out of what it serves
        seen["grep"] = [m["path"] for m in (await backend.agrep("brief")).matches]
        seen["glob"] = sorted(f["path"] for f in (await backend.aglob("*.md")).matches)
        seen["writes"] = [
            (await backend.awrite("/x", "y")).error,
            (await backend.aedit("/tone/words.md", "short", "long")).error,
            (await backend.adelete("/tone/words.md")).error,
            (await backend.aupload_files([("/x", b"y")]))[0].error,
        ]
        with pytest.raises(ConfigurationError, match="asynchronously"):
            backend.ls("/")
        with pytest.raises(ToolError, match="read-only"):
            backend._send_files_update({})
        return "ok"

    result = await harness.wrap(work, id="route", skills=combine(store)).run("go", user="ada")
    assert result.answer == "ok", result.error
    assert seen["root"] == ["/gone/", "/tone/"]
    assert seen["inner"] == ["/tone/SKILL.md", "/tone/words.md"]
    assert seen["read"] == "short" and seen["download"] == (True, "file_not_found")
    assert seen["grep"] == ["/tone/SKILL.md"]
    assert seen["glob"] == ["/tone/SKILL.md", "/tone/words.md"]
    assert seen["writes"] == [module.READ_ONLY] * 3 + ["permission_denied"]
    boxed = deep_agent(sandbox(FakeSandboxes()))
    assert isinstance(boxed["backend"], CompositeBackend) and boxed["skills"] == ["/skills/"]
    assert isinstance(boxed["backend"].default, SandboxBackend)
    outside = module.SkillsBackend()  # outside a run: no skills, nothing served
    assert (await outside.als("/")).entries == []
    assert (await outside.aread("/tone/SKILL.md")).file_data is None


def their_skills(root: Path) -> Any:
    """A Deep Agents backend of the developer's own holding one skill of theirs, under
    ``/their/``."""
    from deepagents.backends import FilesystemBackend

    folder = root / "their" / "house-style"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: house-style\ndescription: Our house style.\n---\nBe terse.\n"
    )
    return FilesystemBackend(root_dir=str(root), virtual_mode=True)


async def test_skills_given_on_wrap_to_a_deep_agent_whose_skills_are_its_own_are_refused(
    harness: Harness, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A graph built with Deep Agents' own ``skills=[...]`` and no ``deep_agent()`` has the
    skills middleware but not the route that serves the run's skills: given skills on
    ``h.wrap`` it is refused, naming the fix; given the harness's, it runs with its own and the
    log says once how to have both."""
    from trellis.contracts import ConfigurationError

    model = ScriptedChatModel(turns=["ok"])
    graph = create_deep_agent(model=model, backend=their_skills(tmp_path), skills=["/their/"])
    with pytest.raises(ConfigurationError, match=r"\*\*deep_agent\(\)"):
        harness.wrap(graph, id="deep-theirs", skills=combine(store_with()))
    async with Harness(skills=combine(store_with())) as h:
        with caplog.at_level("WARNING", logger="trellis.skills"):
            agent = h.wrap(graph, id="deep-theirs-harness")
        assert (await agent.run("go", user="ada")).answer == "ok"
    assert agent.skills is None and caplog.text.count("skills middleware reads") == 1
    system = str(model.seen[0][0].content)
    assert "house-style" in system and "sql-review" not in system


async def test_a_deep_agent_lists_its_own_skills_and_the_harnesss_side_by_side(
    harness: Harness, tmp_path: Path
) -> None:
    model = ScriptedChatModel(turns=[read_file(), "read"])
    given = deep_agent(their_skills(tmp_path))
    graph = create_deep_agent(
        model=model, backend=given["backend"], skills=[*given["skills"], "/their/"]
    )
    agent = harness.wrap(graph, id="deep-both", skills=combine(store_with()))
    assert (await agent.run("go", user="ada")).answer == "read"
    system = str(model.seen[0][0].content)
    assert "sql-review" in system and "house-style" in system
    assert "Check every JOIN." in tool_said(model)
