"""A skill source given once, where each framework takes it (``trellis.skills``:
``ReAct(skills=)``, ``middleware(skills=)``, the skill tools a graph binds, an ``Agent``'s
function tools, ``skills.openai``, ``skills.claude``, ``kimi(skills=)``, ``@skills.given``) —
and every adapter tells its model which skills there are, lets it load one, and the loaded
skill's body and files reach it: its own skills slot where the harness can fill one at run time
(Claude's plugin, Kimi's skills folder, an OpenAI ``SandboxAgent``'s ``Skills``), else
``list_skills``/``load_skill`` and the listing with the run's context. With many skills, Claude Code and Kimi Code list every one their own way;
elsewhere the ones the question is about are listed first and the rest are found with
``list_skills(query=)``."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.adapters import ARMS, BUILDERS, options_of
from tests.support.arm import arm, declaring
from tests.support.kimi import needs_kimi
from tests.support.skills import SkillStore
from trellis import Harness, Runtime, skills, tool
from trellis.contracts import ConfigurationError, RunEventType, RunStatus
from trellis.harness.adapters.claude import SKILLS_BUDGET, SKILLS_BUDGET_ENV, SKILLS_FRACTION
from trellis.harness.skills import (
    LISTING_CHARS,
    NOTE_CHARS,
    REMOVED,
    SKILL_TOOLS,
    SkillSet,
    SkillTools,
    combine,
)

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
#: binds them itself: they bind the skill tools then (``skills.tools(src)``, which read the
#: calling run's skills).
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


def tool_name(tool: Any) -> str:
    """A tool as a model is offered it: its name, a spec (``{"name"}``, OpenAI's
    ``{"function": {"name"}}``) or a tool object."""
    if isinstance(tool, str):
        return tool
    if isinstance(tool, dict):
        return str(tool.get("name") or tool["function"]["name"])
    return str(tool.name)


def results_of(events: list[Any]) -> list[str]:
    return [str(e.data["output"]) for e in events if e.type is RunEventType.TOOL_CALL_RESULT]


@pytest.mark.parametrize("framework", TOOLS_ROUTE)
async def test_a_source_given_to_the_framework_is_told_loaded_and_read_on_every_adapter(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    seen: list[Any] = []
    target, _ = await BUILDERS[framework](harness, [], tmp_path, LOAD, seen=seen, skills=source())
    agent = harness.wrap(target, id=f"once-{framework}")
    events = [e async for e in agent.stream("review my SQL", user="ada")]
    assert events[-1].error is None, events[-1].error
    loaded, file = results_of(events)
    assert "Check every JOIN." in loaded and "- rules.md" in loaded and file == "No SELECT *."
    if seen:  # a function has no model: its context is the listing (below)
        said = seen[0].said()
        assert "- sql-review: Reviews SQL." in said and "load_skill(name)" in said
        assert "How we write." not in said  # a disabled skill stays hidden
        # each skill tool offered once on every call, wherever the framework has them (a
        # graph binding them that the harness also narrows per call among them)
        model = seen[0]
        offers = (
            model.tools
            if framework == "openai_agents"
            else [request.get("tools") or [] for request in model.requests]
        )
        assert offers, framework
        for offer in offers:
            names = [tool_name(t) for t in offer]
            assert names.count("list_skills") == names.count("load_skill") == 1, names


@pytest.mark.parametrize("framework", TOOLS_ROUTE)
async def test_an_agent_armed_with_its_tools_keeps_its_skills_on_every_adapter(
    harness: Harness, tmp_path: Path, framework: str
) -> None:
    """Armed as the live suite arms each engine (``tests.live.engines.made``): the tools given
    after ``h.wrap`` (``arm``) are beside the skill tools ``h.wrap`` gave, never in their
    place."""

    @tool(name="open_orders", side_effects="read")
    def open_orders(month: str) -> str:
        """The open orders of a month."""
        return "none"

    target, tools = await BUILDERS[framework](
        harness, [open_orders], tmp_path, LOAD, skills=source()
    )
    agent = arm(harness.wrap(target, id=f"armed-{framework}"), tools)
    events = [e async for e in agent.stream("review my SQL", user="ada")]
    assert events[-1].error is None, events[-1].error
    loaded, file = results_of(events)
    assert "Check every JOIN." in loaded and file == "No SELECT *."


#: The arms whose framework has a skills slot of its own, which no tool source fills.
SLOTTED = {"claude_agent_sdk", "kimi", "openai-sandbox"}


@pytest.mark.parametrize("arm_name", [a for a in ARMS if a not in SLOTTED])
async def test_a_run_whose_skill_tools_were_removed_fails_saying_so_on_every_arm(
    harness: Harness, tmp_path: Path, arm_name: str
) -> None:
    """``agent.sources`` replaced after ``h.wrap``: the skills given would reach no model, so
    the run fails before the model is asked, never a success that lost them."""
    seen: list[Any] = []
    target, _ = await ARMS[arm_name](harness, [], tmp_path, [], seen=seen, skills=source())
    agent = harness.wrap(target, id=f"removed-{arm_name}")
    agent.sources = []
    result = await agent.run("review my SQL", user="ada")
    assert result.status is RunStatus.ERROR, result
    assert result.error is not None and result.error.code == ConfigurationError.code
    assert f"removed-{arm_name}: {REMOVED}" in result.error.message
    assert not any(getattr(m, "requests", None) for m in seen)  # no model was asked


@pytest.mark.parametrize(
    "arm_name",
    [
        "claude_agent_sdk",
        pytest.param("openai-sandbox", marks=pytest.mark.host_execution),
        pytest.param("kimi", marks=[needs_kimi, pytest.mark.host_execution]),
    ],
)
async def test_an_arm_with_its_own_skills_slot_needs_no_skill_tools(
    harness: Harness, tmp_path: Path, arm_name: str
) -> None:
    target, _ = await ARMS[arm_name](harness, [], tmp_path, [], skills=source())
    agent = harness.wrap(target, id=f"slot-{arm_name}", framework_options=options_of(target))
    agent.sources = []
    result = await agent.run("review my SQL", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error


async def test_tools_a_run_adds_are_beside_its_skill_tools(harness: Harness) -> None:
    @tool(name="open_orders", side_effects="read")
    def open_orders() -> str:
        """The open orders."""
        return "none"

    @skills.given(source())
    async def work(input: str, agent: Runtime) -> list[str]:
        await agent.tools.use(open_orders)
        loaded = await agent.tools.call("load_skill", name="sql-review")
        return [str(loaded), str(await agent.tools.call("open_orders"))]

    result = await harness.wrap(work, id="added").run("go", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    loaded, orders = result.answer
    assert "Check every JOIN." in loaded and orders == "none"


async def test_a_function_given_skills_is_told_them(tmp_path: Path) -> None:
    @skills.given(source())
    async def work(input: str, agent: Runtime) -> str:
        return str(agent.context)

    async with Harness() as h:
        result = await h.wrap(work, id="fn-told").run("review my SQL", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    assert "- sql-review: Reviews SQL." in str(result.answer)


@pytest.mark.host_execution
async def test_claude_gets_the_source_as_its_own_plugin(harness: Harness, tmp_path: Path) -> None:
    options, _ = await BUILDERS["claude_agent_sdk"](harness, [], tmp_path, [], skills=source())
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    result = await harness.wrap(options, id="claude-once").run("go", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    started = json.loads(await asyncio.to_thread(record.read_text))
    [files] = started["plugins"].values()
    assert "Check every JOIN." in files["skills/sql-review/SKILL.md"]
    assert files["skills/sql-review/rules.md"] == "No SELECT *."
    assert "skills/tone/SKILL.md" not in files
    assert "list_skills" not in json.dumps(started["tools"])  # its own slot, no second one


async def test_kimi_gets_the_source_in_its_own_skills_folder(
    harness: Harness, tmp_path: Path
) -> None:
    seen: list[Any] = []
    plan = [("Skill", {"skill": "sql-review"})]
    target, _ = await BUILDERS["kimi"](harness, [], tmp_path, plan, seen=seen, skills=source())
    events = [e async for e in harness.wrap(target, id="kimi-once").stream("go", user="ada")]
    assert events[-1].error is None, events[-1].error
    said = seen[0].said()
    assert "sql-review" in said and "Reviews SQL." in said and "Check every JOIN." in said
    assert "How we write." not in said


@pytest.mark.host_execution
async def test_an_openai_sandbox_agent_gets_the_source_as_its_skills_capability(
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
    target = SandboxAgent(
        name="box",
        instructions="Work.",
        model=model,
        capabilities=[Shell(), skills.openai(source())],
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    governed = declaring(harness, load_skill="read", exec_command="read")
    agent = governed.wrap(target, id="oai-once", framework_options={"run_config": config})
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
    src = combine(many())
    if framework == "function":

        @skills.given(src)
        async def target(input: str, agent: Runtime) -> str:
            contexts.append(str(agent.context))
            return str(await agent.tools.call(*plan[0][0:1], **plan[0][1]))

    else:
        target, _ = await BUILDERS[framework](harness, [], tmp_path, plan, seen=seen, skills=src)
    agent = harness.wrap(target, id=f"many-{framework}")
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

    @skills.given(src)
    async def work(input: str, agent: Runtime) -> list[str]:
        return [
            str(await agent.tools.call("list_skills")),
            str(await agent.tools.call("list_skills", query="disputes invoice")),
        ]

    result = await harness.wrap(work, id="pages").run("go", user="ada")
    whole, searched = result.answer
    assert len(whole) < NOTE_CHARS + 1_000 and "list_skills(query)" in whole
    assert searched.splitlines()[0].startswith("- wire-dispute:")


async def test_a_graph_binds_the_skill_tools_beside_the_harness_tools() -> None:
    """``skills.tools(src)`` are the two, as LangChain tools; ``h.harness_tools()`` has
    neither."""
    async with Harness() as h:
        assert [t.name for t in skills.tools(source())] == ["list_skills", "load_skill"]
        assert not {"list_skills", "load_skill"} & {t.name for t in await h.harness_tools()}


async def test_a_run_given_no_skills_reads_so_from_the_bound_skill_tools(harness: Harness) -> None:
    tools = {t.spec.name: t for t in await SkillTools().resolve()}

    async def work(input: str, agent: Runtime) -> str:
        return await tools["load_skill"].run({"name": "x"})

    result = await harness.wrap(work, id="no-skills").run("go", user="ada")
    assert result.error is not None and "this run has no skills" in result.error.message


def test_something_that_is_no_skills_is_refused() -> None:
    """Wherever skills are given; and a builder of them given none."""
    from deepagents.backends import StateBackend

    from tests.support.chat_model import ScriptedChatModel
    from trellis import ReAct, deep_agent, kimi, middleware

    model = ScriptedChatModel(turns=[])
    entries = [
        lambda: ReAct("s", model, skills=object()),
        lambda: middleware(skills=object()),
        lambda: deep_agent(StateBackend(), skills=object()),
        lambda: kimi(skills=object()),
        lambda: skills.tools(object()),
        lambda: skills.function_tools(object()),
        lambda: skills.openai(object()),
        lambda: skills.claude(object()),
        lambda: skills.given(object()),
    ]
    for entry in entries:
        with pytest.raises(ConfigurationError, match="not skills"):
            entry()
    with pytest.raises(ConfigurationError, match="no skills given"):
        skills.claude(None)
    assert skills.combine is combine


async def test_skills_given_to_the_harness_or_on_wrap_are_refused_saying_where_they_go(
    harness: Harness,
) -> None:
    async def work(input: str, agent: Runtime) -> str:
        return "x"

    calls = (
        lambda: Harness(skills=source()),  # type: ignore[call-arg]
        lambda: harness.wrap(work, id="w", skills=1),  # type: ignore[call-arg]
    )
    for call in calls:
        with pytest.raises(
            TypeError, match=r"\(skills=\) was removed: .*ReAct\(\.\.\., skills=src\)"
        ):
            call()


QUESTION = "A customer says the charge on their invoice is wrong and disputes it. What now?"


@pytest.mark.host_execution
async def test_with_many_skills_claudes_plugin_holds_every_one_and_the_harness_adds_nothing(
    harness: Harness, tmp_path: Path
) -> None:
    options, _ = await BUILDERS["claude_agent_sdk"](
        harness, [], tmp_path, [], skills=combine(many())
    )
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    agent = harness.wrap(options, id="claude-many")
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
    options, _ = await BUILDERS["claude_agent_sdk"](
        harness, [], tmp_path, [], skills=combine(many())
    )
    record = Path(options.env["FAKE_CLAUDE_RECORD"])
    options = dataclasses.replace(options, env={**options.env, **env}, settings=settings)
    agent = harness.wrap(options, id="claude-budget")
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
    target, _ = await BUILDERS["kimi"](
        harness, [], tmp_path, plan, seen=seen, skills=combine(many())
    )
    agent = harness.wrap(target, id="kimi-many")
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
    src = combine(many() if store == "many" else thousands())
    target = SandboxAgent(
        name="box", instructions="Work.", model=model, capabilities=[Shell(), skills.openai(src)]
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    governed = declaring(harness, exec_command="read")
    agent = governed.wrap(target, id=f"oai-{store}", framework_options={"run_config": config})
    result = await agent.run(QUESTION, user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    system = json.loads(model.said())[0][0]  # the instructions of its first call
    if store == "many":
        assert "- wire-dispute:" in system and system.count("- skill-") == 300  # a line each
        return
    assert "- wire-dispute:" not in system and 0 < system.count("- skill-") < 5_000
    assert str(result.answer).count("- wire-dispute:") == 1  # the model's search found it


@pytest.mark.host_execution
async def test_past_the_listing_an_openai_sandbox_agent_is_told_the_load_skill_it_has(
    harness: Harness,
) -> None:
    """The SDK's own ``Skills`` has its ``load_skill``, which takes ``skill_name``: past the
    listing the run is told the rest by name, how to load one with the tool it has —
    ``load_skill(skill_name)``, never the harness's ``load_skill(name)``, which a shared name
    would hide —, and is given ``list_skills``, which the SDK has no equivalent of. The model
    told so loads a skill by that argument, and its search runs."""
    from agents import RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Shell
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    from tests.support.planned import PlannedModel

    plan = [
        ("list_skills", {"query": "invoice dispute"}),
        ("load_skill", {"skill_name": "wire-dispute"}),
    ]
    model = PlannedModel(plan)
    target = SandboxAgent(
        name="box",
        instructions="Work.",
        model=model,
        capabilities=[Shell(), skills.openai(combine(thousands()))],
    )
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    governed = declaring(harness, exec_command="read", load_skill="read")
    agent = governed.wrap(target, id="oai-told", framework_options={"run_config": config})
    result = await agent.run(QUESTION, user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    system = json.loads(model.said())[0][0]
    assert "load_skill(skill_name) reads one" in system and "load_skill(name)" not in system
    assert model.tools[0].count("load_skill") == 1 and "list_skills" in model.tools[0]
    said = json.loads(model.said())[-1][1]
    assert "'status': 'loaded'" in json.dumps(said) or '"status": "loaded"' in json.dumps(said)


async def test_a_graph_with_fixed_tools_carrying_skills_and_no_skill_tool_is_refused_at_wrap(
    harness: Harness,
) -> None:
    """A graph built by hand that binds Deep Agents' file tools on the skills route
    (``deep_agent(skills=)``) and neither skill tool: its model would be told to call
    load_skill, which it does not have."""
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from trellis import deep_agent

    files = FilesystemMiddleware(backend=deep_agent(skills=source())["backend"]).tools

    async def think(state: MessagesState) -> dict[str, Any]:
        return {"messages": []}

    graph = StateGraph(MessagesState)
    graph.add_node("model", think)
    graph.add_node("tools", ToolNode(files))
    graph.add_edge(START, "model")
    with pytest.raises(ConfigurationError, match=r"bind skills\.tools\(src\)"):
        harness.wrap(graph.compile(), id="unbound-graph")


async def test_a_fixed_graph_given_no_skills_is_told_none(harness: Harness, tmp_path: Path) -> None:
    """A graph built by hand without skills is told none (never a tool it does not have), and
    runs."""
    seen: list[Any] = []
    target, _ = await BUILDERS["graph"](harness, [], tmp_path, [], seen=seen)
    agent = harness.wrap(target, id="harness-unbound")
    result = await agent.run("review my SQL", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    assert agent.skills is None and "load_skill" not in seen[0].said()


async def test_two_different_sets_on_one_agent_are_refused_one_given_twice_is_one(
    harness: Harness,
) -> None:
    """An agent takes one set: two built apart (two sources) are refused at ``h.wrap``, saying
    to combine them; the same one given in two places is that one, each skill tool offered
    once."""
    from langchain.agents import create_agent

    from tests.support.chat_model import ScriptedChatModel
    from trellis import middleware

    def graph(bound: Any, carried: Any, model: Any) -> Any:
        return create_agent(model, tools=skills.tools(bound), middleware=middleware(skills=carried))

    two = graph(source(), source(), ScriptedChatModel(turns=[]))
    with pytest.raises(ConfigurationError, match=r"two different sets of skills.*combine"):
        harness.wrap(two, id="two-sets")
    src, model = source(), ScriptedChatModel(turns=["ok"])
    agent = harness.wrap(graph(src, src, model), id="one-set")
    assert agent.skills is src
    result = await agent.run("review my SQL", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    offered = list(model.requests[0]["tools"])
    assert offered.count("list_skills") == offered.count("load_skill") == 1, offered


async def test_a_sub_agents_skills_are_its_own_not_its_parents(harness: Harness) -> None:
    """Skills a helper carries (``ReAct(skills=)``, given as a sub-agent) stay the helper's:
    its parent, given none, carries none and is told none."""
    from tests.support.chat_model import ScriptedChatModel
    from trellis import ReAct

    helper = ReAct("You review SQL.", ScriptedChatModel(turns=[]), skills=source())
    model = ScriptedChatModel(turns=["ok"])
    parent = ReAct(
        "You help.",
        model,
        subagents=[{"name": "reviewer", "description": "Checks queries.", "runnable": helper}],
    )
    agent = harness.wrap(parent, id="parent")
    assert agent.skills is None
    result = await agent.run("hello", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    offered = list(model.requests[0]["tools"])
    assert not {"list_skills", "load_skill"} & set(offered), offered
    assert "Reviews SQL." not in str(model.seen[0][0].content)  # no listing of the helper's


async def test_an_openai_agents_skill_tools_are_offered_once_after_its_own(
    harness: Harness,
) -> None:
    """``skills.function_tools(src)`` among an ``Agent``'s tools: the harness takes them off a
    copy and gives each run the two as its own, once each, after the agent's own; the
    ``Agent`` given keeps its tools."""
    from agents import Agent, function_tool

    from tests.support.openai_model import ScriptedModel

    @function_tool
    def find_order(order: str) -> str:
        """Find an order by its number."""
        return order

    given = skills.function_tools(source())
    model = ScriptedModel([("load_skill", '{"name": "sql-review"}'), "done"])
    agent = Agent(name="desk", instructions="s", model=model, tools=[find_order, *given])
    wrapped = harness.wrap(agent, id="desk")
    assert agent.tools == [find_order, *given] and wrapped.skills is not None
    result = await wrapped.run("review my SQL", user="ada")
    assert result.status is RunStatus.SUCCESS, result.error
    [first, *_] = model.tools
    assert first.count("list_skills") == first.count("load_skill") == 1, first
    assert first.index("find_order") < first.index("list_skills") < first.index("load_skill")
    assert "Check every JOIN." in json.dumps(model.inputs[-1])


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

    @skills.given(combine(store))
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

    agent = harness.wrap(work, id="thousands")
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


def one_skill(name: str, body: str, label: str = "store") -> SkillSet:
    store = SkillStore(label)
    store.put(name, body, description=f"What {name} is for.")
    return combine(store)


def offered(model: Any, call: int) -> tuple[bool, str]:
    """Whether a model call was offered the skill tools (both or neither), and its instructions."""
    names = set(model.tools[call])
    assert not names & set(SKILL_TOOLS) or names >= set(SKILL_TOOLS), names
    return bool(names & set(SKILL_TOOLS)), model.system[call] or ""


@pytest.mark.parametrize("reached", ["handoff", "agent_tool"])
async def test_only_the_openai_agent_that_carries_skills_is_given_them(
    harness: Harness, reached: str
) -> None:
    """A team where the specialist alone carries skills — handed off to (and handing back, a
    cycle), or run by an agent tool: its ``load_skill`` reads them, and it is told their listing.
    The first agent carries none: offered no skill tool and told of no skill, before and after
    the specialist ran. Given them, a triage agent did the specialist's work itself."""
    from agents import Agent

    from tests.support.openai_model import ScriptedModel

    load = ("load_skill", {"name": "sql-review"})
    if reached == "handoff":
        turns: list[Any] = [("transfer_to_inventory", {}), load, ("transfer_to_desk", {}), "done"]
    else:
        turns = [("ask_inventory", {"input": "review"}), load, "reviewed", "done"]
    model = ScriptedModel(turns)
    inventory = Agent(name="inventory", model=model, tools=skills.function_tools(source()))
    desk = Agent(name="desk", model=model, instructions="Route.")
    if reached == "handoff":
        desk.handoffs = [inventory]
        inventory.handoffs = [desk]
    else:
        desk.tools = [inventory.as_tool(tool_name="ask_inventory", tool_description="Ask.")]
    agent = harness.wrap(desk, id=f"reached-{reached}")
    events = [e async for e in agent.stream("go", user="u")]
    assert events[-1].error is None, events[-1].error
    assert any("Check every JOIN." in r for r in results_of(events)), results_of(events)
    for call in (0, 3):  # the first agent, before and after
        given, said = offered(model, call)
        assert not given and "sql-review" not in said and "load_skill" not in said, said
    given, said = offered(model, 1)
    assert given and said.count("- sql-review: Reviews SQL.") == 1, said


async def test_the_first_openai_agents_skills_are_not_told_an_agent_that_carries_none(
    harness: Harness,
) -> None:
    from agents import Agent

    from tests.support.openai_model import ScriptedModel

    model = ScriptedModel([("transfer_to_writer", {}), "done"])
    writer = Agent(name="writer", model=model)
    tools = skills.function_tools(source())
    desk = Agent(name="desk", model=model, tools=tools, handoffs=[writer])
    done = await harness.wrap(desk, id="first-carries").run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    given, said = offered(model, 0)
    assert given and "- sql-review: Reviews SQL." in said
    given, said = offered(model, 1)
    assert not given and "sql-review" not in said, said


async def test_two_openai_specialists_of_different_skills_each_have_their_own(
    harness: Harness,
) -> None:
    from agents import Agent

    from tests.support.openai_model import ScriptedModel

    model = ScriptedModel(
        [
            ("transfer_to_sales", {}),
            ("load_skill", {"name": "review"}),
            ("transfer_to_stock", {}),
            ("load_skill", {"name": "review"}),
            ("load_skill", {"name": "reorder"}),
            "done",
        ]
    )
    reorder = skills.function_tools(one_skill("reorder", "Order 10.", "stock"))
    stock = Agent(name="stock", model=model, tools=reorder)
    review = skills.function_tools(one_skill("review", "Sum paid.", "sales"))
    sales = Agent(name="sales", model=model, tools=review, handoffs=[stock])
    agent = harness.wrap(Agent(name="desk", model=model, handoffs=[sales, stock]), id="two-sets")
    events = [e async for e in agent.stream("go", user="u")]
    assert events[-1].error is None, events[-1].error
    read = [r for r in results_of(events) if "assistant" not in r]
    assert "Sum paid." in read[0] and "no skill 'review'" in read[1] and "Order 10." in read[2]
    _, sales_told = offered(model, 1)
    _, stock_told = offered(model, 3)
    assert "- review:" in sales_told and "- reorder:" not in sales_told
    assert "- reorder:" in stock_told and "- review:" not in stock_told


async def test_an_openai_sandbox_specialists_slot_lists_every_skill_it_carries(
    harness: Harness,
) -> None:
    """A ``SandboxAgent`` handed off to carries its skills in the SDK's own slot: every one is
    listed there, however many — the run's tools for the rest are the first agent's, which
    is told none."""
    from agents import Agent, RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    from tests.support.openai_model import ScriptedModel

    held = thousands()
    model = ScriptedModel([("transfer_to_box", {}), "done"])
    slot = [skills.openai(combine(held))]
    box = SandboxAgent(name="box", instructions="Work.", model=model, capabilities=slot)
    desk = Agent(name="desk", model=model, handoffs=[box])
    config = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
    agent = harness.wrap(desk, id="box-carries", framework_options={"run_config": config})
    done = await agent.run("go", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    first, last = (min(held.kept)[0], max(held.kept)[0])
    assert first not in offered(model, 0)[1]
    said = model.system[1] or ""
    assert first in said and last in said


async def test_openai_agents_given_one_source_share_the_runs_one_pin(harness: Harness) -> None:
    """The source given to two agents, each with tools of its own made from it: one listing
    and one version of each skill in the run."""
    from agents import Agent

    from tests.support.openai_model import ScriptedModel

    store = SkillStore()
    store.put("review", "Sum paid.", description="Reviews.")
    model = ScriptedModel([("transfer_to_b", {}), ("load_skill", {"name": "review"}), "done"])
    b = Agent(name="b", model=model, tools=skills.function_tools(store))
    a = Agent(name="a", model=model, tools=skills.function_tools(store), handoffs=[b])
    events = [e async for e in harness.wrap(a, id="one-pin").stream("go", user="u")]
    assert events[-1].error is None, events[-1].error
    assert "Sum paid." in results_of(events)[1] and store.lists == 1
    assert "- review: Reviews." in offered(model, 1)[1]


def test_an_openai_team_whose_skills_cannot_be_told_apart_is_refused(harness: Harness) -> None:
    """Two sets on one agent of the team, and two agents' different sources of one label (a
    resumed run reads its skills back by it)."""
    from agents import Agent

    a, b = (skills.function_tools(one_skill(n, "x")) for n in ("a", "b"))
    twice = Agent(name="desk", handoffs=[Agent(name="both", tools=[*a, *b])])
    with pytest.raises(ConfigurationError, match="two different sets of skills"):
        harness.wrap(twice, id="twice")
    alike = Agent(name="desk", handoffs=[Agent(name="a", tools=a), Agent(name="b", tools=b)])
    with pytest.raises(ConfigurationError, match="labelled store"):
        harness.wrap(alike, id="alike")
