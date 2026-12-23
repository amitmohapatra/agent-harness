"""W5 questions on every adapter, ``ReAct`` and Way 2: labelled options and several picks, a
form from a pydantic model with widget hints, the asker's own screen; the answer checked by the
one check agent-runs makes; whoever waits is told (a run hook, in process); a sub-agent's
question carried to its parent whole, and told once; a question asked once, though the model
words the call it was asked in differently when it makes it again."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Final

import pytest
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

import trellis
from tests.support.adapters import ARMS, BUILDERS, MORE_ARMS, options_of
from tests.support.arm import arm, native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.planned import Call, Reworded
from trellis import Harness, Hooks, Rewrite, Runtime, Settings, ask_user, tool
from trellis.contracts import (
    ConfigurationError,
    InterruptReason,
    Option,
    RunEvent,
    RunStart,
    RunStatus,
    ToolCall,
    ToolOutcome,
)
from trellis.harness.adapters.claude import QUESTION_TOOL
from trellis.harness.asking import Question
from trellis.harness.bridges.resumed import RESUMED_ASKED
from trellis.harness.events import DECISION
from trellis.harness.result import Result
from trellis.harness.runs import LocalRuns
from trellis.harness.tools.ask import ASK_USER
from trellis.testing import Reviewer

PLANS = [Option(value="a", label="Plan A", description="the small one"), "b", "c"]


@tool(side_effects="read")
async def pick_plans(customer: str) -> str:
    """Ask the customer's account manager which plans to offer."""
    runtime = trellis.current()
    assert runtime is not None
    picked = await runtime.ask(
        f"Which plans for {customer}?",
        options=PLANS,
        multiple=True,
        component="plan-picker",
        props={"customer": customer},
        assignee="role:sales",
    )
    return ",".join(picked)


@tool(side_effects="read")
async def pick_drink(drinks: list[str]) -> str:
    """Ask the customer which of the drinks to order."""
    runtime = trellis.current()
    assert runtime is not None
    picked = await runtime.ask(
        "Which one?", options=[Option(value=str(n), label=d) for n, d in enumerate(drinks)]
    )
    return drinks[int(picked)]


class Answers(Hooks):
    """Each ask that ran: the question it asked and what it read — ``ask_user``'s, or its
    framework's own question tool's (its first question)."""

    def __init__(self) -> None:
        self.answers: list[tuple[str, str]] = []

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
        if call.tool == ASK_USER:
            self.answers.append((call.args["question"], str(outcome.output)))
        elif call.tool.endswith(QUESTION_TOOL):
            self.answers.append((call.args["questions"][0]["question"], str(outcome.output)))
        return outcome


def read(framework: str, tmp: Path, hooked: Answers, *expected: tuple[str, str]) -> bool:
    """Whether the asks that ran are ``expected``, each answer within what the model read:
    Claude's ``AskUserQuestion``'s from what it ran with (the scripted CLI's log), any other's
    from its result (``hooked``)."""
    if framework == "claude_agent_sdk":
        ran = [json.loads(line) for log in sorted(tmp.glob("*.builtins.jsonl"))
               for line in log.read_text().splitlines()]  # fmt: skip
        said = [(q, str(a)) for r in ran if r["tool"] == QUESTION_TOOL
                for q, a in r["args"]["answers"].items()]  # fmt: skip
    elif framework in OWN_QUESTION:  # Kimi's: its call as made again, in the words it chose
        # then (the question the person saw is the pause's: ``asked_of``), its answer the one
        said = [(want, got) for (_, got), (want, _) in zip(hooked.answers, expected, strict=False)]
    else:
        said = hooked.answers
    return len(said) == len(expected) and all(
        q == want and answer in got for (q, got), (want, answer) in zip(said, expected, strict=True)
    )


#: The adapters whose framework has a question tool of its own (``AskUserQuestion``: Claude
#: Code's scripted, Kimi Code's itself): the run's one ask where its agent declares no
#: ``ask_user`` and a person reads the run (``asks``), as these tests' runs are.
OWN_QUESTION: Final = ("claude_agent_sdk", "kimi")


def asks(framework: str) -> list[Any]:
    """The agent's declared ask: ``ask_user``, but none where its framework's own asks."""
    return [] if framework in OWN_QUESTION else [ask_user()]


def asked_of(framework: str, result: Result) -> str | None:
    """The question ``result`` waits on, as its model worded it: a framework's own question
    tool's says its options below it."""
    if result.interrupt is None:
        return None
    question = result.interrupt.question
    return question.splitlines()[0] if framework in OWN_QUESTION else question


def asking(framework: str, said: str, again: str, options: tuple[str, str]) -> Call:
    """A question the model asks — worded ``again`` when it makes the call again — with the
    one ask tool it is offered: ``ask_user`` in words, or its framework's own, a choice of
    ``options`` (Kimi's takes two at least)."""
    if framework in OWN_QUESTION:

        def own(words: str) -> dict[str, Any]:
            labelled = [{"label": o, "description": ""} for o in options]
            return {"questions": [{"question": words, "options": labelled}]}

        return QUESTION_TOOL, Reworded(own(said), again=own(again))
    return ASK_USER, Reworded({"question": said}, again={"question": again})


class Address(BaseModel):
    street: str
    zip: int


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_choice_of_labelled_options_with_several_picks_on_every_adapter(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    plan: list[Call] = [("pick_plans", {"customer": "acme"})]
    target, tools = await ARMS[framework](harness, [pick_plans], tmp_path, plan)
    agent = arm(
        harness.wrap(target, id=f"plans-{framework}", framework_options=options_of(target)),
        tools,
    )
    paused = await agent.run("offer plans to acme", user="ada")
    asked = paused.interrupt
    assert asked is not None and asked.reason is InterruptReason.CHOICE, paused
    assert asked.options == PLANS and asked.multiple and asked.ui == "choice"
    assert (asked.component, asked.props, asked.assignee) == (
        "plan-picker",
        {"customer": "acme"},
        "role:sales",
    )
    # a lone pick is a list of it ("a" is ["a"]); a string naming no option is no list of them
    with pytest.raises(ConfigurationError, match="not a list of the options"):
        await agent.resume(asked.interrupt_id, "answer", answer="z", reviewer="lee")
    with pytest.raises(ConfigurationError, match="not among the options"):
        await agent.resume(asked.interrupt_id, "answer", answer=["a", "z"], reviewer="lee")
    done = await Reviewer({"plan-picker": ["a", "c"]}).settle(agent, paused)
    assert done.status is RunStatus.SUCCESS and done.answer == "Done. a,c", done


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_a_question_is_asked_once_though_the_model_words_its_call_anew(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """#203: a framework that runs a resumed run again from its input (OpenAI Agents), or
    tells its model to repeat the paused call (Claude, Kimi), has the model make ``ask_user``
    again — with other words. It is the call the person answered: not asked again."""
    plan = [asking(framework, "Which day?", "What day should it be?", ("Friday", "Monday"))]
    target, tools = await ARMS[framework](harness, asks(framework), tmp_path, plan)
    hooked = Answers()
    agent = arm(
        harness.wrap(
            target, id=f"once-{framework}", hooks=[hooked], framework_options=options_of(target)
        ),
        tools,
    )
    paused = await agent.run("book the room", user="ada")
    assert paused.interrupt is not None and asked_of(framework, paused) == "Which day?", paused
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="Friday", reviewer="ada"
    )
    assert done.status is RunStatus.SUCCESS, done.interrupt  # asked once
    # and the answer is what the model read, for the question the person saw
    assert read(framework, tmp_path, hooked, ("Which day?", "Friday")), hooked.answers


class Reconsiders(ScriptedChatModel):
    """A model that, asked again from the same input, asks the user in words — unless it is told
    which call the person answered about, which it then makes again, in other words."""

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        read = [m.text for m in messages if isinstance(m, ToolMessage)]
        told = any("paused at your call to ask_user" in m.text for m in messages)
        if read:
            turn: Any = f"Refunded the {read[-1]}."
        elif not self.seen:
            turn = (ASK_USER, {"question": "Which order?"})
        elif told:
            turn = (ASK_USER, {"question": "Which order do you mean?"})
        else:
            turn = "There are two orders. Which one should I refund?"
        self.turns.append(turn)
        return super()._generate(messages, *args, **kwargs)


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("framework", ["function", "langgraph"])
async def test_a_model_asked_again_from_the_input_is_told_the_question_the_person_answered(
    harness: Harness, framework: str
) -> None:
    """A function, and a graph with no checkpointer, run again from their input when a run
    resumes, and a model may decide otherwise this time: it is told which call the person
    answered about, as a resumed Claude session and an OpenAI agent are. Told nothing, it
    asked again in words: the run ended ``SUCCESS``, the answer read by nobody."""
    model = Reconsiders(turns=[])
    tools = await native_tools(harness, ask_user(), framework="langgraph", without=["runs"])

    async def loop(input: str, agent: Runtime) -> str:
        messages: list[Any] = [SystemMessage(agent.context or "-"), HumanMessage(input)]
        while True:
            reply = await model.bind_tools(tools).ainvoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.text
            by_name = {t.name: t for t in tools}
            messages += [await by_name[c["name"]].ainvoke(c) for c in reply.tool_calls]

    target = loop if framework == "function" else create_agent(model, tools=tools)
    agent = arm(harness.wrap(target, id=f"told-{framework}"), [ask_user()])
    paused = await agent.run("Refund the Smith order.", user="ada")
    assert paused.interrupt is not None and paused.interrupt.question == "Which order?", paused
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="lamp", reviewer="ada"
    )
    assert done.status is RunStatus.SUCCESS and done.answer == "Refunded the lamp.", done
    args = json.dumps({"question": "Which order?"})
    told = RESUMED_ASKED.format(tool=ASK_USER, args=args)
    assert not any(told in m.text for m in model.seen[0])
    assert any(told in m.text for m in model.seen[-1])


async def test_a_function_that_reads_no_context_is_not_warned_of_the_call_it_is_told_of(
    harness: Harness,
) -> None:
    """Plain code makes the call again by itself: what a model would be told of it is no memory
    context that reached nothing."""

    async def code(input: str, agent: Runtime) -> str:
        return str(await agent.tools.call(pick_plans, customer="Acme"))

    agent = harness.wrap(code, id="plain-code")
    paused = await agent.run("offer", user="ada")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=["a"], reviewer="lee")
    assert done.status is RunStatus.SUCCESS and done.answer == "a", done
    assert not agent._unreached_said


class Decided(Answers):
    """A framework's own question as the decision point saw it: the words each ``before_tool``
    hook was asked about, and each ``decision`` entry on the run's stream; ``rewrite``: the
    hook asks this instead."""

    def __init__(self, rewrite: str | None = None) -> None:
        super().__init__()
        self.rewrite = rewrite
        self.before: list[str] = []
        self.decisions: list[dict[str, Any]] = []

    async def on_run_start(self, run: Runtime) -> None:
        run.events.listen(self._event)

    def _event(self, event: RunEvent) -> None:
        data = event.data
        if data.get("name") == DECISION and str(data.get("tool", "")).endswith(QUESTION_TOOL):
            self.decisions.append(data)

    async def before_tool(self, call: ToolCall) -> Rewrite | None:
        if not call.tool.endswith(QUESTION_TOOL):
            return None
        [question] = call.args["questions"]
        self.before.append(question["question"])
        if self.rewrite is None:
            return None
        return Rewrite({**call.args, "questions": [{**question, "question": self.rewrite}]})


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("rewrite", [None, "Which weekday?"], ids=["as made", "rewritten"])
@pytest.mark.parametrize("again", ["Which day?", "What day should it be?"], ids=["same", "other"])
@pytest.mark.parametrize("framework", OWN_QUESTION)
async def test_a_question_made_again_is_decided_once(
    harness: Harness, framework: str, again: str, rewrite: str | None, tmp_path: Path
) -> None:
    """The model makes its framework's own question again after the resume, in the same words
    or in others: it is the call the person answered, decided once — its ``before_tool`` hooks
    see it once, in the words the model first made it with, the person sees it as decided (a
    hook's ``Rewrite``), and the run's stream has one ``decision`` entry for it."""
    plan = [asking(framework, "Which day?", again, ("Friday", "Monday"))]
    target, tools = await BUILDERS[framework](harness, asks(framework), tmp_path, plan)
    hooked = Decided(rewrite)
    agent = arm(harness.wrap(target, id=f"decided-{framework}", hooks=[hooked]), tools)
    paused = await agent.run("book the room", user="ada")
    assert paused.interrupt is not None, paused
    assert paused.interrupt.question.startswith(rewrite or "Which day?"), paused.interrupt
    done = await agent.resume(
        paused.interrupt.interrupt_id, "answer", answer="Friday", reviewer="ada"
    )
    assert done.status is RunStatus.SUCCESS, done.interrupt
    assert hooked.before == ["Which day?"]
    assert len(hooked.decisions) == 1, hooked.decisions


@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_an_answer_is_for_the_call_the_person_saw(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """A tool's own question follows from its arguments (here the options, in their order). The
    model makes the call again with them in another order: the person's pick is the drink they
    saw at that place, not the one now there."""
    drinks = Reworded({"drinks": ["tea", "coffee"]}, again={"drinks": ["coffee", "tea"]})
    plan: list[Call] = [("pick_drink", drinks)]
    target, tools = await ARMS[framework](harness, [pick_drink], tmp_path, plan)
    agent = arm(
        harness.wrap(target, id=f"saw-{framework}", framework_options=options_of(target)), tools
    )
    paused = await agent.run("order a drink", user="ada")
    asked = paused.interrupt
    seen = [Option(value="0", label="tea"), Option(value="1", label="coffee")]
    assert asked is not None and asked.options == seen, paused
    done = await agent.resume(asked.interrupt_id, "answer", answer="1", reviewer="ada")
    assert done.status is RunStatus.SUCCESS, done.interrupt
    assert done.answer == "Done. coffee"


@pytest.mark.usefixtures("attended")
@pytest.mark.parametrize("framework", [*BUILDERS, *MORE_ARMS])
async def test_two_questions_are_each_asked_once_though_both_calls_are_worded_anew(
    harness: Harness, framework: str, tmp_path: Path
) -> None:
    """The second resume makes a framework that runs again from its input repeat both calls,
    and one that goes on in its session only the second: each reads its own answer."""
    plan = [asking(framework, "Which day?", "What day?", ("Friday", "Monday")),
            asking(framework, "Which room?", "What room?", ("Blue", "Green"))]  # fmt: skip
    target, tools = await ARMS[framework](harness, asks(framework), tmp_path, plan)
    hooked = Answers()
    agent = arm(
        harness.wrap(
            target, id=f"twice-{framework}", hooks=[hooked], framework_options=options_of(target)
        ),
        tools,
    )
    first = await agent.run("book the room", user="ada")
    assert first.interrupt is not None and asked_of(framework, first) == "Which day?", first
    second = await agent.resume(
        first.interrupt.interrupt_id, "answer", answer="Friday", reviewer="a"
    )
    assert second.interrupt is not None and asked_of(framework, second) == "Which room?", second
    done = await agent.resume(second.interrupt.interrupt_id, "answer", answer="Blue", reviewer="a")
    assert done.status is RunStatus.SUCCESS, done.interrupt
    # each call ran once, as the one the person answered
    assert read(framework, tmp_path, hooked, ("Which day?", "Friday"), ("Which room?", "Blue"))


async def test_a_form_from_a_model_with_widget_hints_reads_the_answer_back(
    harness: Harness,
) -> None:
    async def fn(input: str, agent: Runtime) -> Any:
        address = await agent.ask(
            "Where to?", form=Address, ui_schema={"street": {"ui:widget": "textarea"}}
        )
        assert isinstance(address, Address)
        return f"{address.street} {address.zip}"

    agent = harness.wrap(fn, id="shipping")
    paused = await agent.run("ship it", user="ada")
    asked = paused.interrupt
    assert asked is not None and asked.ui == "form"
    assert asked.expects == Address.model_json_schema()
    assert asked.ui_schema == {"street": {"ui:widget": "textarea"}}
    with pytest.raises(ConfigurationError, match="does not fit"):
        await agent.resume(asked.interrupt_id, "answer", answer={"street": "x"}, reviewer="a")
    done = await agent.resume(
        asked.interrupt_id, "answer", answer={"street": "Main 1", "zip": 10115}, reviewer="a"
    )
    assert done.answer == "Main 1 10115"


async def test_a_question_that_cannot_be_asked_is_refused_where_it_is_asked(
    harness: Harness,
) -> None:
    async def fn(input: str, agent: Runtime) -> Any:
        kinds: dict[str, dict[str, Any]] = {
            "both": {"form": Address, "expects": {"type": "string"}},
            "props": {"props": {"a": 1}},
            "twice": {"options": ["a", Option(value="a")]},
            "multiple": {"multiple": True},
            "schema": {"expects": {"type": "nothing"}},
        }
        return await agent.ask("Which?", **kinds[input])

    agent = harness.wrap(fn, id="refused")
    for kind, why in (
        ("both", "give form= .* or expects=, not both"),
        ("props", "props are a component's"),
        ("twice", "distinct values"),
        ("multiple", "multiple needs options"),
        ("schema", "not a valid JSON Schema"),
    ):
        failed = await agent.run(kind, user="u")
        assert failed.error is not None and failed.status is RunStatus.ERROR
        assert failed.error.code == ConfigurationError.code
        assert re.search(why, failed.error.message), (kind, failed.error.message)


async def test_way_2_asks_the_same_question_through_its_own_run_store() -> None:
    runs = LocalRuns()
    run = await runs.start(RunStart(tenant_id="acme", agent_id="mine", input="x"))
    question = Question("Where to?", form=Address)
    interrupt = question.interrupt(tenant="acme", run_id=run.run_id)
    await runs.pause(interrupt, checkpoint={"step": 1})
    reviewer = Reviewer({"Where to?": {"street": "Main 1", "zip": 1}})
    resumed = await runs.resume(reviewer.resolution(interrupt), tenant="acme")
    assert resumed.last_resolution is not None
    assert question.answer(resumed.last_resolution) == Address(street="Main 1", zip=1)
    with pytest.raises(ConfigurationError, match="is not a Address"):
        question.answer(reviewer.resolution(interrupt).model_copy(update={"answer": {"zip": 1}}))


# --------------------------------------------------------------------------- telling people


class Telling(Hooks):
    """Telling whoever waits, in process: a run hook that sees each pause (what a webhook
    receiver does with agent-runs)."""

    def __init__(self) -> None:
        self.told: list[str] = []

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        asked = result.interrupt
        # a sub-agent's question is its parent's to answer: told once, as the parent's run
        if result.status is RunStatus.PAUSED and asked is not None and run.parent is None:
            call = f"; call {asked.tool_call.tool}" if asked.tool_call is not None else ""
            self.told.append(f"{asked.question} (for {asked.assignee}{call}) /runs/{run.run_id}")


async def test_without_agent_runs_a_run_hook_tells_whoever_waits() -> None:
    """``LocalRuns`` has no webhooks: a run hook (``on_run_end`` with a ``PAUSED`` result) is
    how a pause is told in process — the question, whose it is, the call under approval and
    the run to answer."""
    telling = Telling()
    async with Harness(config=Settings()) as h:
        assert isinstance(h.runs, LocalRuns)

        @tool(side_effects="irreversible")
        def wire(amount: int) -> str:
            """Wire."""
            return "wired"

        async def fn(input: str, agent: Runtime) -> Any:
            plan = await agent.ask("Which plan?", options=["a", "b"], assignee="role:sales")
            return f"{plan}: {await agent.tools.call('wire', amount=5)}"

        agent = arm(h.wrap(fn, id="telling", hooks=[telling]), [wire])
        done = await Reviewer({"Which plan?": "a", "wire": "approve"}).run(agent, "go", user="ada")
    assert done.answer == "a: wired"
    assert telling.told == [
        f"Which plan? (for role:sales) /runs/{done.run_id}",
        f"Approve wire? wire is irreversible. Allow once, or deny. (for None; call wire) "
        f"/runs/{done.run_id}",
    ]


async def test_a_sub_agents_question_is_carried_whole_and_told_once() -> None:
    telling = Telling()
    async with Harness(config=Settings()) as h:

        async def child(input: str, agent: Runtime) -> Any:
            return await agent.ask(
                "Which plan?",
                options=PLANS,
                multiple=True,
                component="plan-picker",
                props={"for": "child"},
                ui_schema={"x": 1},
            )

        helper = h.wrap(child, id="helper", hooks=[telling])

        async def parent(input: str, agent: Runtime) -> Any:
            return await agent.tools.call("helper", message="pick")

        boss = arm(h.wrap(parent, id="boss", hooks=[telling]), [helper])
        paused = await boss.run("go", user="ada")
        asked = paused.interrupt
        assert asked is not None
        assert (asked.multiple, asked.component, asked.props, asked.ui_schema) == (
            True,
            "plan-picker",
            {"for": "child"},
            {"x": 1},
        )
        assert telling.told == [f"Which plan? (for user:ada) /runs/{paused.run_id}"]  # once
        done = await boss.resume(asked.interrupt_id, "answer", answer=["b"], reviewer="lee")
        assert done.answer == ["b"]
