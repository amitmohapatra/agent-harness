"""A skill source given once — ``h.wrap(..., skills=src)``, or ``Harness(skills=src)`` for every
agent — and every adapter tells its model which skills there are, lets it load one, and the
loaded skill's body and files reach it, with no setup of the framework's own: its own skills
slot where the harness can fill one at run time (Claude's plugin, Kimi's skills folder, an
OpenAI ``SandboxAgent``'s ``Skills``), else ``list_skills``/``load_skill`` and the listing with
the run's context. With many skills, Claude Code and Kimi Code list every one their own way;
elsewhere the ones the question is about are listed first and the rest are found with
``list_skills(query=)``."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.adapters import BUILDERS
from tests.support.arm import declaring
from tests.support.skills import SkillStore
from trellis import Harness, Runtime, skills
from trellis.contracts import ConfigurationError, RunEventType, RunStatus
from trellis.harness.adapters.claude import SKILLS_BUDGET, SKILLS_BUDGET_ENV, SKILLS_FRACTION
from trellis.harness.skills import LISTING_CHARS, NOTE_CHARS, SkillSet, SkillTools, combine

#: Adapters with no skills slot the harness can fill at run time: the skill tools and the
#: listing with the run's context.
TOOLS_ROUTE = [
    "function",
    "react",
    "langgraph",
    "middleware",
    "graph",
    "deepagents",
    "openai_agents",
]
#: Graphs whose tools are fixed when they are built — a graph built by hand, whose model node
#: binds them itself: they bind the harness's tools then (``h.harness_tools()``, which reads
#: the calling run's skills). A ``create_agent`` or Deep Agents graph is offered the skill
#: tools with each model call, as with ``middleware()``.
FIXED = {"graph"}
LOAD = [
    ("load_skill", {"name": "sql-review"}),
    ("load_skill", {"name": "sql-review", "path": "rules.md"}),
]


def source() -> SkillSet:
    store = SkillStore()
    store.put(
        "sql-review",
        "Check every JOIN.",
        description="Reviews SQL.",
        files={"rules.md": "No SELECT *."},
    )
    store.put("tone", "Be brief.", description="How we write.", enabled=False)  # hidden
    return combine(store)


def results_of(events: list[Any]) -> list[str]:
    return [str(e.data["output"]) for e in events if e.type is RunEventType.TOOL_CALL_RESULT]


@pytest.mark.parametrize("framework", TOOLS_ROUTE)
async def test_a_source_given_on_wrap_is_told_loaded_and_read_on_every_adapter(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    seen: list[Any] = []
    bound = [SkillTools()] if framework in FIXED else []
    target, _ = await BUILDERS[framework](harness, bound, tmp_path, LOAD, seen=seen)
    agent = harness.wrap(target, id=f"once-{framework}", skills=source())
    events = [e async for e in agent.stream("review my SQL", user="ada")]
    assert events[-1].error is None, events[-1].error
    loaded, file = results_of(events)
    assert "Check every JOIN." in loaded and "- rules.md" in loaded and file == "No SELECT *."
    if seen:  # a function has no model: its context is the listing (below)
        said = seen[0].said()
        assert "- sql-review: Reviews SQL." in said and "load_skill(name)" in said
        assert "How we write." not in said  # a disabled skill stays hidden


async def test_a_function_is_told_the_skills_given_on_the_harness(tmp_path: Path) -> None:
    async def work(input: str, agent: Runtime) -> str:
        return str(agent.context)

    async with Harness(skills=source()) as h:
        result = await h.wrap(work, id="fn-told").run("review my SQL", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    assert "- sql-review: Reviews SQL." in str(result.answer)


@pytest.mark.host_execution
async def test_claude_gets_the_source_given_on_wrap_as_its_own_plugin(
    harness: Harness, tmp_path: Path
) -> None:
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [])
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    result = await harness.wrap(options, id="claude-once", skills=source()).run("go", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    started = json.loads(await asyncio.to_thread(record.read_text))
    [files] = started["plugins"].values()
    assert "Check every JOIN." in files["skills/sql-review/SKILL.md"]
    assert files["skills/sql-review/rules.md"] == "No SELECT *."
    assert "skills/tone/SKILL.md" not in files
    assert "list_skills" not in json.dumps(started["tools"])  # its own slot, no second one


async def test_kimi_gets_the_source_given_on_wrap_in_its_own_skills_folder(
    harness: Harness, tmp_path: Path
) -> None:
    seen: list[Any] = []
    target, _ = await BUILDERS["kimi"](
        harness, [], tmp_path, [("Skill", {"skill": "sql-review"})], seen=seen
    )
    events = [
        e
        async for e in harness.wrap(target, id="kimi-once", skills=source()).stream(
            "go", user="ada"
        )
    ]
    assert events[-1].error is None, events[-1].error
    said = seen[0].said()
    assert "sql-review" in said and "Reviews SQL." in said and "Check every JOIN." in said
    assert "How we write." not in said


@pytest.mark.host_execution
async def test_an_openai_sandbox_agent_gets_the_source_given_on_wrap_as_its_skills_capability(
    harness: Harness,
) -> None:
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    from tests.support.planned import PlannedModel

    model = PlannedModel(
        [
            ("load_skill", {"skill_name": "sql-review"}),
            (
                "exec_command",
                {"cmd": "cat .agents/sql-review/SKILL.md .agents/sql-review/rules.md"},
            ),
        ]
    )
    target = SandboxAgent(name="box", instructions="Work.", model=model, capabilities=[Shell()])
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    governed = declaring(harness, load_skill="read", exec_command="read")
    agent = governed.wrap(
        target, id="oai-once", skills=source(), framework_options={"run_config": config}
    )
    result = await agent.run("review", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    assert "Check every JOIN." in str(result.answer) and "No SELECT *." in str(result.answer)
    assert "Reviews SQL." in model.said() and "list_skills" not in model.said()


# --------------------------------------------------------------------------- many skills
WORDS = [
    "ledger",
    "payroll",
    "shipment",
    "warehouse",
    "onboarding",
    "badge",
    "laptop",
    "vacation",
    "expense",
    "travel",
    "visa",
    "pension",
    "audit",
    "contract",
    "vendor",
    "tender",
    "forecast",
    "churn",
    "backlog",
    "sprint",
    "incident",
    "outage",
    "rollback",
    "deploy",
    "cluster",
    "quota",
    "license",
    "renewal",
    "survey",
    "webinar",
    "podcast",
    "newsletter",
    "brochure",
    "trademark",
    "patent",
    "lawsuit",
    "settlement",
    "grant",
    "scholarship",
    "cafeteria",
    "parking",
]


def many(n: int = 300) -> SkillStore:
    """``n`` skills of other kinds, and one about a disputed invoice — named to sort last."""
    store = SkillStore()
    for i in range(n):
        a, b, c = (
            WORDS[i % len(WORDS)],
            WORDS[(i * 7 + 3) % len(WORDS)],
            WORDS[(i * 13 + 5) % len(WORDS)],
        )
        store.put(
            f"skill-{i:03d}",
            f"Steps {i}.",
            description=f"Handles {a} {b} and {c} requests for team {i}.",
        )
    store.put(
        "wire-dispute",
        "Open a dispute ticket.",
        description="When a customer disputes an invoice charge.",
    )
    return store


@pytest.mark.parametrize("framework", ["function", "middleware", "openai_agents"])
async def test_with_many_skills_every_one_is_listed_and_the_model_searches_in_its_own_words(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    plan = [("list_skills", {"query": "invoice dispute"})]
    seen: list[Any] = []
    contexts: list[str] = []
    if framework == "function":

        async def target(input: str, agent: Runtime) -> str:
            contexts.append(str(agent.context))
            return str(await agent.tools.call(*plan[0][0:1], **plan[0][1]))

    else:
        target, _ = await BUILDERS[framework](harness, [], tmp_path, plan, seen=seen)
    agent = harness.wrap(target, id=f"many-{framework}", skills=combine(many()))
    question = "A customer says the charge on their invoice is wrong and disputes it. What now?"
    events = [e async for e in agent.stream(question, user="ada")]
    assert events[-1].error is None, events[-1].error
    told = contexts[0] if contexts else seen[0].said()
    assert "- wire-dispute: When a customer disputes an invoice charge." in told
    # every one with what it is for, within the cap: none by name only, nothing ranked
    assert all(f"- skill-{i:03d}: Handles " in told for i in range(300))
    assert "Other skills, by name only: " not in told
    found = results_of(events)[0] if framework != "function" else str(events[-1].data.get("result"))
    assert found.splitlines()[0].startswith("- wire-dispute:")


async def test_list_skills_pages_and_searches(harness: Harness) -> None:
    src = combine(many())

    async def work(input: str, agent: Runtime) -> list[str]:
        return [
            str(await agent.tools.call("list_skills")),
            str(await agent.tools.call("list_skills", query="disputes invoice")),
        ]

    result = await harness.wrap(work, id="pages", skills=src).run("go", user="ada")
    whole, searched = result.answer
    assert len(whole) < NOTE_CHARS + 1_000 and "list_skills(query)" in whole
    assert searched.splitlines()[0].startswith("- wire-dispute:")


async def test_the_harness_tools_a_graph_binds_have_the_skill_tools_with_a_harness_source() -> None:
    async with Harness(skills=source()) as given, Harness() as none:
        assert {"list_skills", "load_skill"} <= {t.name for t in await given.harness_tools()}
        assert not {"list_skills", "load_skill"} & {t.name for t in await none.harness_tools()}


async def test_a_run_given_no_skills_reads_so_from_the_bound_skill_tools(harness: Harness) -> None:
    tools = {t.spec.name: t for t in await SkillTools().resolve()}

    async def work(input: str, agent: Runtime) -> str:
        return await tools["load_skill"].run({"name": "x"})

    result = await harness.wrap(work, id="no-skills").run("go", user="ada")
    assert result.error is not None and "this run has no skills" in result.error.message


def test_something_that_is_no_skills_is_refused() -> None:
    with pytest.raises(Exception, match="not skills"):
        Harness(skills=object())  # type: ignore[arg-type]
    assert skills.combine is combine


QUESTION = "A customer says the charge on their invoice is wrong and disputes it. What now?"


@pytest.mark.host_execution
async def test_with_many_skills_claudes_plugin_holds_every_one_and_the_harness_adds_nothing(
    harness: Harness, tmp_path: Path
) -> None:
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [])
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    agent = harness.wrap(options, id="claude-many", skills=combine(many()))
    result = await agent.run(QUESTION, user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    started = json.loads(await asyncio.to_thread(record.read_text))
    [files] = started["plugins"].values()
    written = {p.split("/")[1] for p in files if p.startswith("skills/")}
    assert written == {f"skill-{i:03d}" for i in range(300)} | {"wire-dispute"}  # Claude's way
    assert "Steps 299." in files["skills/skill-299/SKILL.md"]  # the last one too, whole
    offered = json.dumps(started["tools"])
    assert "list_skills" not in offered and "load_skill" not in offered  # none of the harness's
    assert "More skills than" not in json.dumps(started)  # nor a word on them
    # Claude Code's listing budget raised as claude.ai raises it: each one with its description
    assert started["skills_budget"] == str(SKILLS_BUDGET)


#: a team's own word on Claude Code's listing budget: the options' ``env``, the options'
#: ``settings``, the process's environment; and the budget the CLI starts with
OWN_BUDGET: list[tuple[dict[str, str], str | None, str | None, str | None]] = [
    ({SKILLS_BUDGET_ENV: "12000"}, None, None, "12000"),
    ({}, json.dumps({SKILLS_FRACTION: 0.02}), None, None),  # their fraction: no budget
    ({}, None, "9000", "9000"),
]


@pytest.mark.parametrize("own", OWN_BUDGET, ids=["options-env", "options-settings", "process-env"])
async def test_a_teams_own_skill_listing_budget_stands(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    own: tuple[dict[str, str], str | None, str | None, str | None],
) -> None:
    env, settings, process, budget = own
    if process is not None:
        monkeypatch.setenv(SKILLS_BUDGET_ENV, process)
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [])
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    options = dataclasses.replace(options, env={**options.env, **env}, settings=settings)
    agent = harness.wrap(options, id="claude-budget", skills=combine(many()))
    result = await agent.run(QUESTION, user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    started = json.loads(await asyncio.to_thread(record.read_text))
    assert started["skills_budget"] == budget


async def test_without_skills_claude_codes_listing_budget_is_its_own(
    harness: Harness, tmp_path: Path
) -> None:
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [])
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    agent = harness.wrap(options, id="claude-bare")
    result = await agent.run(QUESTION, user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    started = json.loads(await asyncio.to_thread(record.read_text))
    assert started["skills_budget"] is None


async def test_with_many_skills_kimis_folder_holds_every_one_and_kimi_loads_the_last(
    harness: Harness, tmp_path: Path
) -> None:
    seen: list[Any] = []
    plan = [("Skill", {"skill": "skill-299"})]
    target, _ = await BUILDERS["kimi"](harness, [], tmp_path, plan, seen=seen)
    agent = harness.wrap(target, id="kimi-many", skills=combine(many()))
    events = [e async for e in agent.stream(QUESTION, user="ada")]
    assert events[-1].error is None, events[-1].error
    said = seen[0].said()
    listed = said.split("Steps 299.")[0]  # what Kimi listed before it read the last one
    assert all(f"requests for team {i}." in listed for i in range(300))  # every one
    assert "When a customer disputes an invoice charge." in listed  # each with what it is for
    assert "Steps 299." in said  # Kimi's own Skill read the last one
    assert not any("list_skills" in n or "load_skill" in n for ns in seen[0].offered() for n in ns)
    assert "More skills than" not in said


@pytest.mark.host_execution
@pytest.mark.parametrize("store", ["many", "thousands"])
async def test_with_many_skills_an_openai_sandbox_agent_lists_what_fits_and_finds_the_rest(
    harness: Harness, store: str
) -> None:
    """The SDK's own ``Skills`` lists every skill whose lines fit :data:`LISTING_CHARS`, by
    name: 300 of them, each with what it is for, and no skill tool beside it. Past that, the
    rest are named and the run gets ``list_skills``: the model searches in its own words."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    from tests.support.planned import PlannedModel

    plan = [("list_skills", {"query": "invoice dispute"})] if store == "thousands" else []
    model = PlannedModel(plan)
    target = SandboxAgent(name="box", instructions="Work.", model=model, capabilities=[Shell()])
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    governed = declaring(harness, exec_command="read")
    skills = combine(many() if store == "many" else thousands())
    agent = governed.wrap(
        target, id=f"oai-{store}", skills=skills, framework_options={"run_config": config}
    )
    result = await agent.run(QUESTION, user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    system = json.loads(model.said())[0][0]  # the instructions of its first call
    if store == "many":
        assert "- wire-dispute:" in system and system.count("- skill-") == 300  # a line each
        return
    assert "- wire-dispute:" not in system and 0 < system.count("- skill-") < 5_000
    assert str(result.answer).count("- wire-dispute:") == 1  # the model's search found it


@pytest.mark.parametrize("framework", sorted(FIXED))
async def test_a_graph_with_fixed_tools_and_no_skill_tool_bound_is_refused_at_wrap(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """Its model would be told to call load_skill, which it does not have."""
    target, _ = await BUILDERS[framework](harness, [], tmp_path, [])
    with pytest.raises(ConfigurationError, match=r"Harness\(skills=.*h\.harness_tools\(\)"):
        harness.wrap(target, id=f"unbound-{framework}", skills=source())


async def test_a_harness_source_skips_a_fixed_graph_that_binds_no_skill_tool(
    tmp_path: Path,
) -> None:
    """Given on the harness, for every agent: a graph built by hand without the skill tools is
    told none (never a tool it does not have), and runs."""
    seen: list[Any] = []
    async with Harness(skills=source()) as h:
        target, _ = await BUILDERS["graph"](h, [], tmp_path, [], seen=seen)
        agent = h.wrap(target, id="harness-unbound")
        result = await agent.run("review my SQL", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    assert agent.skills is None and "load_skill" not in seen[0].said()


def thousands(n: int = 5_000) -> SkillStore:
    """``n`` skills of other kinds in one source, and one about a disputed invoice, named to
    sort last."""
    store = SkillStore(cheap_checks=True)
    for i in range(n):
        a, b = WORDS[i % len(WORDS)], WORDS[(i * 7 + 3) % len(WORDS)]
        store.put(f"skill-{i:04d}", "x", description=f"Handles {a} and {b} for team {i}.")
    store.put(
        "wire-dispute",
        "Open a dispute ticket.",
        description="When a customer disputes an invoice charge.",
    )
    return store


async def test_with_5000_skills_a_run_is_told_the_capped_listing_and_finds_the_rest(
    harness: Harness,
) -> None:
    store = thousands()

    async def work(input: str, agent: Runtime) -> list[str]:
        pages, page = [], 1
        while True:
            said = str(await agent.tools.call("list_skills", page=page))
            pages.append(said)
            if "list_skills(page=" not in said:
                break
            page += 1
        found = str(await agent.tools.call("list_skills", query="team 4321 skill-4321"))
        return [str(agent.context), found, *pages]

    agent = harness.wrap(work, id="thousands", skills=combine(store))
    result = await agent.run(QUESTION, user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    told, found, *pages = result.answer
    listing = told[told.index("## Skills") :]
    described, named = listing.split("\nOther skills, by name only: ")
    lines = [x for x in described.splitlines() if x.startswith("- ")]
    assert sum(map(len, lines)) <= LISTING_CHARS and lines[0].startswith("- skill-0000:")
    assert named.endswith("list_skills(query) finds them with what each is for.")
    by_name = named[: named.index(". load_skill(name)")].split(", ")
    assert len(by_name) + len(lines) == 5_001  # every one, once
    assert "- skill-4321:" not in described and "skill-4321" in by_name  # by name only
    assert "wire-dispute" in by_name  # sorts last: the model searches for it, in its words
    assert found.startswith("- skill-4321:")  # what it is for: found
    listed = [
        x
        for p in pages
        for x in p.splitlines()
        if x.startswith("- skill-") or x.startswith("- wire")
    ]
    assert len(listed) == 5_001  # paging reaches the end, each once
    again = await agent.run(QUESTION, user="ada")
    assert again.status is RunStatus.SUCCESS and store.lists == 1  # unchanged: not listed again
