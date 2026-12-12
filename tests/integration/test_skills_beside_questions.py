"""A plain question asked of an agent that has skills: the model reads the question as the user
asked it, and the skills listing after the instructions — never beside the question. The
harness moves a LangGraph agent's context into the user's message (``middleware.with_question``:
memory's context is new each question, and a prompt cache keeps only a request's start); the
skills listing went with it, labelled as memory, next to every question. Deep Agents' own
skills middleware, Claude Code and the OpenAI SDK's ``Skills`` capability put theirs in the
instructions; so does the harness now, for ``ReAct``, ``ReAct`` on Deep Agents, a
``create_agent`` graph with ``middleware()`` and a plain OpenAI ``Agent`` (whose context the
harness sends in the user's turn too)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agents import Agent, SQLiteSession
from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from tests.integration.test_fired_runs_everywhere import _read
from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.memory import FakeMemoryService
from tests.support.openai_model import ScriptedModel
from tests.support.skills import SkillStore
from trellis import Harness, Hooks, ReAct, Settings, middleware, tool
from trellis import skills as sk
from trellis.contracts import RunStatus
from trellis.harness.history import ASKED_WITH, NOTED_WITH
from trellis.harness.middleware import ModelHooks
from trellis.harness.sandbox import default_files
from trellis.harness.skills import LISTING_CHARS, MORE, NOTE, NOTE_CHARS, combine

INSTRUCTIONS = "You are a helpful assistant."
SKILLS = {
    "sql-review": "Reviews SQL queries for slow joins.",
    "release-notes": "Drafts release notes from commits.",
    "invoice-check": "Checks an invoice's totals and tax.",
}
HEADING = NOTE.splitlines()[0]  # "## Skills"

#: each agent the harness tells its skills where it moves the context into the question,
#: given ``skills`` where it takes them
BUILDS: dict[str, Callable[..., Any]] = {
    "react": lambda model, tools, skills=None: ReAct(
        INSTRUCTIONS, model, tools=tools, skills=skills
    ),
    "react-deep": lambda model, tools, skills=None: ReAct(
        INSTRUCTIONS, model, tools=tools, backend=default_files(), skills=skills
    ),
    "create_agent": lambda model, tools, skills=None: create_agent(
        model, tools=tools, system_prompt=INSTRUCTIONS, middleware=middleware(skills=skills)
    ),
}


def store_of(skills: dict[str, str], tenant: str = "default") -> SkillStore:
    store = SkillStore()
    for name, description in skills.items():
        store.put(name, f"Steps for {name}.", owner=tenant, description=description)
    return store


def system_of(call: list[BaseMessage]) -> str:
    [system] = [m for m in call if isinstance(m, SystemMessage)]
    return system.text


def asked_of(call: list[BaseMessage]) -> HumanMessage:
    return [m for m in call if isinstance(m, HumanMessage)][-1]


def parts_of(message: BaseMessage) -> list[str]:
    content = message.content
    if isinstance(content, str):
        return [content]
    return [p["text"] for p in content if isinstance(p, dict) and p.get("type") == "text"]


def text_of(message: BaseMessage) -> str:
    return "".join(parts_of(message))


def only_in_instructions(call: list[BaseMessage]) -> None:
    """The listing in the system message, after the instructions and before the day; in no
    other message."""
    system = system_of(call)
    assert INSTRUCTIONS in system and HEADING in system, system
    assert system.index(INSTRUCTIONS) < system.index(HEADING) < system.index("It is now")
    others = [m for m in call if not isinstance(m, SystemMessage)]
    assert all(HEADING not in text_of(m) for m in others), [text_of(m) for m in others]


@pytest.mark.parametrize("build", BUILDS)
async def test_a_plain_question_is_asked_as_it_is_and_the_skills_are_in_the_instructions(
    build: str,
) -> None:
    model = ScriptedChatModel(turns=["Paris.", "Berlin."])
    async with Harness(config=Settings()) as h:
        agent = h.wrap(BUILDS[build](model, [], combine(store_of(SKILLS))), id=build)
        first = await agent.run("What is the capital of France?", user="ada", thread="t")
        second = await agent.run("And of Germany?", user="ada", thread="t")
    assert first.status is RunStatus.SUCCESS and second.status is RunStatus.SUCCESS, first.error
    one, two = model.seen[0], model.seen[-1]
    only_in_instructions(one)
    assert all(f"- {n}: {d}" in system_of(one) for n, d in SKILLS.items())
    # the question as the user asked it; before it, marked off, only what the harness says of
    # the conversation (its first message), which is about this question
    *told, asked = parts_of(asked_of(one))
    assert asked == "What is the capital of France?"
    assert all(t.startswith(NOTED_WITH.split("{")[0]) and "## This conversation" in t for t in told)
    # the next turn: the same instructions (a prompt cache keeps them), the listing in no
    # earlier message either
    only_in_instructions(two)
    assert system_of(two) == system_of(one)
    assert parts_of(asked_of(two))[-1] == "And of Germany?"


async def test_a_graph_given_model_hooks_alone_is_told_the_listing_once() -> None:
    # its own middleware places the listing, and the harness's narrowing copy of the graph
    # (``middleware._narrow``, innermost) places it again on the same request: said once
    model = ScriptedChatModel(turns=["Paris."])
    async with Harness(config=Settings()) as h:
        graph = create_agent(
            model,
            tools=[*await h.harness_tools(), *sk.tools(combine(store_of(SKILLS)))],
            system_prompt=INSTRUCTIONS,
            middleware=[ModelHooks()],
        )
        done = await h.wrap(graph, id="hooks").run("What is the capital of France?", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    call = model.seen[0]
    only_in_instructions(call)
    assert system_of(call).count(HEADING) == 1
    assert parts_of(asked_of(call))[-1] == "What is the capital of France?"


@pytest.mark.parametrize("build", BUILDS)
async def test_with_no_skill_nothing_is_said_of_skills(build: str) -> None:
    model = ScriptedChatModel(turns=["Paris."])
    async with Harness(config=Settings()) as h:
        await h.wrap(BUILDS[build](model, []), id=build).run("Capital of France?", user="ada")
    said = [text_of(m) for m in model.seen[0]]
    assert all(HEADING not in s for s in said), said
    assert asked_of(model.seen[0]).content == "Capital of France?"


@pytest.mark.parametrize("build", BUILDS)
async def test_memorys_context_stays_with_the_question_and_the_skills_go_to_the_instructions(
    build: str,
) -> None:
    """Memory's context is new each question: it stays marked off in the user's message
    (``ASKED_WITH``); the skills listing is not part of it — on every agent the harness moves
    the context into the question for."""
    service = FakeMemoryService()
    model = ScriptedChatModel(turns=["Email."])
    skills = combine(store_of(SKILLS, tenant=str(service.tenant)))  # the tenant its key names
    async with Harness(config=Settings(), memory=service.client()) as h:
        agent = h.wrap(BUILDS[build](model, [], skills), id="remembers")
        done = await agent.run("How should I reach them?", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    only_in_instructions(model.seen[0])
    [told, question] = asked_of(model.seen[0]).content
    assert isinstance(told, dict) and told["text"].startswith(ASKED_WITH.split("{")[0])
    assert service.context_text in told["text"] and HEADING not in told["text"]
    assert question == {"type": "text", "text": "How should I reach them?"}


async def test_an_openai_agent_with_memory_is_told_its_skills_in_its_instructions_only() -> None:
    """Memory on, a plain OpenAI ``Agent``: memory's context marked off in the user's turn
    before the question, the listing after the instructions and in no item of the input."""
    service = FakeMemoryService()
    model = ScriptedModel(["Email."])
    skills = combine(store_of(SKILLS, tenant=str(service.tenant)))
    given = sk.function_tools(skills)
    agent = Agent(name="desk", instructions=INSTRUCTIONS, model=model, tools=given)
    async with Harness(config=Settings(), memory=service.client()) as h:
        done = await h.wrap(agent, id="desk").run("How should I reach them?", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    [system] = model.system
    openai_listed(system)
    assert HEADING not in json.dumps(model.inputs)
    *told, asked = model.inputs[-1][-1]["content"]
    assert asked == {"type": "input_text", "text": "How should I reach them?"}
    assert any(service.context_text in t["text"] for t in told), told


#: one question in English and in Hindi: the listing is the same for both
ASKED = (
    "Reconcile the ledger against the bank statements",
    "बैंक स्टेटमेंट से लेजर का मिलान करो",
)


def listing_of(call: list[BaseMessage]) -> str:
    system = system_of(call)
    return system[system.index(HEADING) : system.index("It is now")]


async def listings(build: str, crowd: dict[str, str]) -> list[str]:
    """The listing each of :data:`ASKED` is told with, the question the user's alone."""
    out = []
    for asked in ASKED:
        model = ScriptedChatModel(turns=["Done."])
        async with Harness(config=Settings()) as h:
            agent = h.wrap(BUILDS[build](model, [], combine(store_of(crowd))), id=build)
            await agent.run(asked, user="ada")
        call = model.seen[0]
        only_in_instructions(call)
        assert asked_of(call).content == asked
        out.append(listing_of(call))
    return out


@pytest.mark.parametrize("build", BUILDS)
async def test_the_listing_is_the_same_whatever_language_the_question_is_in(build: str) -> None:
    """The listing does not follow the question's words: every skill, by name, with what each
    is for, up to :data:`LISTING_CHARS` (what Claude Code's listing is raised to), so the model
    reads them all and picks in whatever language it was asked. Ranked by the words a question
    shares with each skill past 8,000 characters, a question in Hindi shared none, and the
    skill it needed was told by name only."""
    crowd = {f"skill-{n:03}": f"Handles routine chore number {n} for the team." for n in range(300)}
    crowd["zz-ledger-reconcile"] = "Reconciles the general ledger against bank statements."
    assert NOTE_CHARS < sum(len(f"- {n}: {d}") for n, d in crowd.items()) < LISTING_CHARS
    english, hindi = await listings(build, crowd)
    assert english == hindi
    assert all(f"- {n}: {d}" in english for n, d in crowd.items())
    assert MORE.split("{")[0] not in english  # nothing by name only: every one fits


@pytest.mark.parametrize("build", BUILDS)
async def test_past_the_listing_the_rest_are_named_whatever_the_question(build: str) -> None:
    """Past :data:`LISTING_CHARS` the skills after the cap, by name, are named only
    (:data:`MORE`) — the same listing whatever the question: the model finds what each is for
    with ``list_skills(query)``, in its own words, as Claude Code's model searches its tools."""
    crowd = {
        f"skill-{n:04}": f"Handles routine chore number {n} for the team." for n in range(2_500)
    }
    crowd["zz-ledger-reconcile"] = "Reconciles the general ledger against bank statements."
    assert sum(len(f"- {n}: {d}") for n, d in crowd.items()) > LISTING_CHARS
    english, hindi = await listings(build, crowd)
    assert english == hindi
    described, named = english.split(MORE.split("{")[0])
    lines = [x for x in described.splitlines() if x.startswith("- ")]
    assert sum(map(len, lines)) <= LISTING_CHARS and lines[0].startswith("- skill-0000: Handles")
    assert "zz-ledger-reconcile" in named and "- zz-ledger-reconcile:" not in described


async def test_a_resumed_run_is_told_its_skills_in_the_instructions_too() -> None:
    @tool(side_effects="irreversible")
    def publish(text: str) -> str:
        """Publish a text."""
        return f"published {text}"

    model = ScriptedChatModel(turns=[("publish", {"text": "x"}), "Published."])
    async with Harness(config=Settings()) as h:
        skills = combine(store_of(SKILLS))
        agent = h.wrap(ReAct(INSTRUCTIONS, model, tools=[publish], skills=skills), id="paused")
        paused = await agent.run("Publish x", user="ada")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
        done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="lead")
    assert done.answer == "Published.", done.error
    for call in model.seen:
        only_in_instructions(call)
        assert text_of(asked_of(call)) == "Publish x"


def openai_listed(system: str | None) -> str:
    """An OpenAI ``Agent``'s instructions on a model call, the listing after its own and
    before the day."""
    assert system is not None and HEADING in system, system
    assert system.index(INSTRUCTIONS) < system.index(HEADING) < system.index("It is now")
    return system


async def test_a_plain_openai_agent_is_told_its_skills_in_its_instructions() -> None:
    """A plain OpenAI ``Agent`` gets the harness's skill tools and the listing (a
    ``SandboxAgent`` gets the SDK's own ``Skills`` capability): after its instructions on every
    model call, as that capability lists them — never in the user's turn with the question."""
    model = ScriptedModel(["Paris.", "Berlin.", "Rome."])
    given = sk.function_tools(combine(store_of(SKILLS)))
    agent = Agent(name="desk", instructions=INSTRUCTIONS, model=model, tools=given)
    async with Harness(config=Settings()) as h:
        wrapped = h.wrap(agent, id="desk")
        alone = await wrapped.run("What is the capital of France?", user="ada")
        await wrapped.run("What is the capital of Germany?", user="ada", thread="t")
        await wrapped.run("And of Italy?", user="ada", thread="t")
    assert alone.status is RunStatus.SUCCESS, alone.error
    systems = [openai_listed(s) for s in model.system]
    assert all(f"- {n}: {d}" in systems[0] for n, d in SKILLS.items())
    assert len(set(systems)) == 1  # the same instructions each turn: a prompt cache keeps them
    assert model.inputs[0] == [{"role": "user", "content": "What is the capital of France?"}]
    assert HEADING not in json.dumps(model.inputs)
    *told, asked = model.inputs[-1][-1]["content"]
    assert asked == {"type": "input_text", "text": "And of Italy?"}
    assert all("## This conversation" in t["text"] for t in told)


async def test_an_openai_agent_with_a_session_of_its_own_is_told_its_skills_once(
    tmp_path: Path,
) -> None:
    """With a session of the developer's own the context is said in the instructions (that
    session keeps the conversation only): the listing once, before the day, not again with
    the rest of the context after it; nothing of it in the session."""
    model = ScriptedModel(["Paris."])
    own = SQLiteSession("own", tmp_path / "s.db")
    given = sk.function_tools(combine(store_of(SKILLS)))
    agent = Agent(name="desk", instructions=INSTRUCTIONS, model=model, tools=given)
    async with Harness(config=Settings()) as h:
        done = await h.wrap(agent, id="desk").run(
            "What is the capital of France?",
            user="ada",
            thread="t",
            framework_options={"session": own},
        )
    assert done.status is RunStatus.SUCCESS, done.error
    [system] = model.system
    listed = openai_listed(system)
    assert listed.count(HEADING) == 1
    assert "## This conversation" in listed.split("It is now", 1)[1]
    assert HEADING not in json.dumps(model.inputs)
    assert HEADING not in json.dumps(await own.get_items())


class SkillsRead(Hooks):
    """The skills the run's model read, as the harness saw them (``sandbox.skills_read``)."""

    def __init__(self) -> None:
        self.read: set[str] | None = None

    async def on_run_end(self, run: Any, result: Any) -> None:
        from trellis.harness.sandbox import skills_read

        self.read = skills_read(run)


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_question_no_skill_fits_reads_no_skill_on_every_arm(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """Skills given, a question none of them is for: the model is told the skills it has and
    reads none — the run answers with no skill read, the question reaching it as asked."""
    seen: list[Any] = []
    skills = combine(store_of(SKILLS))
    target, tools = await ARMS[framework](harness, [], tmp_path, [], seen=seen, skills=skills)
    hooks = SkillsRead()
    wrapped = harness.wrap(
        target, id=f"plain-{framework}", hooks=[hooks], framework_options=options_of(target)
    )
    done = await arm(wrapped, tools).run("What is the capital of France?", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert hooks.read == set(), hooks.read
    if seen:  # a function target has no model
        sent = _read(seen[0])
        assert "What is the capital of France?" in sent, sent[-2000:]
