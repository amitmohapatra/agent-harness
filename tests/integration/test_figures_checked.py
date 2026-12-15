"""An answer stating figures nothing its model was given holds is sent back once
(``middleware.figures_checked``): the model computes them with a tool, or answers without them.
A follow-up's figure worked out in the model's head is the commonest wrong one."""

from __future__ import annotations

import logging
from typing import Any, Final

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests.support.arm import native_tools
from tests.support.chat_model import ScriptedChatModel
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, Hooks, ReAct, Runtime, middleware, sandbox, tool
from trellis.contracts import RunEventType, RunStatus
from trellis.harness import budget
from trellis.harness import sandbox as sandbox_module
from trellis.harness.middleware import FIGURES
from trellis.harness.result import Result


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> FakeSandboxes:
    """The shell the harness gives an agent by itself, on a fake provider: a tool that computes."""
    provider = FakeSandboxes()
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(provider))
    return provider


@tool(side_effects="read")
def sales(region: str) -> str:
    """A region's Q3 revenue."""
    return '{"east": 157733.89, "west": 216700}'


def told(model: ScriptedChatModel, call: int) -> str:
    last = model.seen[call][-1]
    return str(last.content) if isinstance(last, HumanMessage) else ""


def warned(events: list[Any]) -> list[str]:
    return [
        e.data["code"]
        for e in events
        if e.type is RunEventType.CUSTOM and e.data.get("name") == "warning"
    ]


async def test_a_figure_worked_out_by_hand_is_sent_back_once_and_computed(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    turns: list[Any] = [
        ("sales", {"region": "all"}),
        "East would need about £188,000 to match, and 1.0355 times its margin.",
        ("execute", {"command": "python3 -c 'print(157733.89 + 216700)'"}),
        "Together east and west made £374,433.89, and more: £999,999.",
    ]
    model = ScriptedChatModel(turns=turns)
    agent = harness.wrap(
        ReAct(model=model, tools=[sales], system_prompt="You analyse sales."), id="figures"
    )
    events = [e async for e in agent.stream("what would east need?", user="ada")]
    done = events[-1]
    assert done.outcome is not None and done.outcome.value == "success", done
    # told which figures, with the tool that computes them: its draft answer before it
    said = FIGURES.format(figures="188000, 1.0355", verb="are", them="them", tools="execute")
    assert told(model, 2) == said and "188,000" in str(model.seen[2][-2].content)
    assert boxes.commands[-1].startswith("python3")
    # once a run: its next answer is the run's, whatever it states
    assert done.data["result"].endswith("£999,999.") and len(model.seen) == 4
    assert warned(events).count("figures") == 1


async def test_an_answer_whose_figures_are_backed_is_the_runs_as_it_is(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    turns: list[Any] = [("sales", {"region": "all"}), "East made £157,733.89, about £158k."]
    model = ScriptedChatModel(turns=turns)
    agent = harness.wrap(
        ReAct(model=model, tools=[sales], system_prompt="You analyse sales."), id="figures-backed"
    )
    done = await agent.run("how did east do?", user="ada")
    assert done.status is RunStatus.SUCCESS and len(model.seen) == 2


async def test_no_tool_to_compute_with_or_no_check_asked_for_leaves_the_answer(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """Sent back only where the model can do something about it (a tool that computes is
    offered) and the run checks its answers (``without=["grounding"]``: not)."""
    answer = "East would need about £188,000."
    for name, without in (("no-code", ["code"]), ("no-check", ["grounding"])):
        model = ScriptedChatModel(turns=[("sales", {"region": "all"}), answer])
        agent = harness.wrap(
            ReAct(model=model, tools=[sales], system_prompt="You analyse sales."),
            id=f"figures-{name}",
        )
        done = await agent.run("what would east need?", user="ada", without=without)
        assert done.status is RunStatus.SUCCESS and done.answer == answer
        assert len(model.seen) == 2, name


async def test_a_reply_with_neither_answer_nor_call_leaves_the_first_answer(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    answer = "East would need about £188,000."
    model = ScriptedChatModel(turns=[("sales", {"region": "all"}), answer, ""])
    agent = harness.wrap(
        ReAct(model=model, tools=[sales], system_prompt="You analyse sales."), id="figures-empty"
    )
    done = await agent.run("what would east need?", user="ada")
    assert done.status is RunStatus.SUCCESS and done.answer == answer


@tool(side_effects="read")
def stock(sku: str) -> str:
    """A SKU's units on hand in the warehouse."""
    return '{"sku": "SKU-6810", "on_hand": 1985}'


async def test_a_year_like_stock_a_tool_returned_is_backed_as_the_answer_writes_it(
    harness: Harness, boxes: FakeSandboxes, caplog: pytest.LogCaptureFixture
) -> None:
    """A stock of 1985 restated as "1,985": the answer the tool backs is the run's, after two
    model calls. It was sent back as unbacked (a year is no figure, and the tool's bare 1985
    was read as one), and the model ran a shell command to "compute" it and answered again."""
    answer = "SKU-6810 has 1,985 units on hand in the warehouse right now."
    model = ScriptedChatModel(turns=[("stock", {"sku": "SKU-6810"}), answer])
    agent = harness.wrap(
        ReAct(model=model, tools=[stock], system_prompt="You track stock."), id="figures-year"
    )
    events = [e async for e in agent.stream("how many SKU-6810 are on hand?", user="ada")]
    done = events[-1]
    assert done.outcome is not None and done.outcome.value == "success", done
    assert done.data["result"] == answer and len(model.seen) == 2
    assert not boxes.commands and "figures" not in warned(events)
    assert "asked again" not in caplog.text


@tool(side_effects="read")
def priced(floor: int) -> str:
    """The SKUs priced at ``floor`` or more, with their margin (every row)."""
    return (
        '[{"sku": "SKU-00005", "margin": 1250.40}, {"sku": "SKU-00012", "margin": 980.15}, '
        '{"sku": "SKU-00038", "margin": 1515.30}, {"sku": "SKU-00077", "margin": 402.65}]'
    )


#: A page of the rows, and a totals row over every row (the four margins: 4148.50) that no
#: message states — a correct sum the check flags (the paged catalogue's shape).
MARKDOWN: Final = (
    "| SKU | Margin |\n|---|---:|\n| SKU-00005 | £1,250.40 |\n| SKU-00012 | £980.15 |\n"
    "| Total | £4,148.50 |\n\nTwo more SKUs are on the next page."
)
HTML: Final = (
    "<table><tr><th>SKU</th><th>Margin</th></tr><tr><td>SKU-00005</td>"
    '<td style="background:#e6f4ea;width:120px">£1,250.40</td></tr><tr><td>SKU-00012</td>'
    '<td style="background:#fdecea;width:120px">£980.15</td></tr><tr><td>Total</td>'
    '<td style="font-weight:700">£4,148.50</td></tr></table>'
)


class Spending(Hooks):
    """What the run spent, as it ended."""

    spent: dict[str, float]

    async def on_run_end(self, run: Runtime, result: Result) -> None:
        self.spent = budget.spent(run)


@pytest.mark.parametrize("first", [MARKDOWN, HTML], ids=["markdown", "html"])
async def test_a_correct_figure_the_check_flagged_keeps_the_first_answer_as_it_is(
    harness: Harness, boxes: FakeSandboxes, caplog: pytest.LogCaptureFixture, first: str
) -> None:
    """The model told its total has no source states the same total again, in another format:
    the check agreed, and the run's answer is the first, byte for byte — its table kept."""
    again = "The total margin over the four SKUs is £4,148.50."
    model = ScriptedChatModel(turns=[("priced", {"floor": 400}), first, again])
    agent = harness.wrap(
        ReAct(model=model, tools=[priced], system_prompt="You list the catalogue."),
        id="figures-agreed",
        hooks=[spending := Spending()],
    )
    with caplog.at_level(logging.DEBUG, logger="trellis.run"):
        done = await agent.run("list the SKUs priced £400 or more", user="ada")
    assert done.status is RunStatus.SUCCESS and len(model.seen) == 3
    assert "4148.50" in told(model, 2)
    assert done.answer == first
    assert spending.spent["model_calls"] == 3, spending.spent  # each model call counted once
    agreed = [r for r in caplog.records if "the figure check agreed" in r.getMessage()]
    assert len(agreed) == 1 and agreed[0].levelno == logging.DEBUG
    assert done.run_id in agreed[0].getMessage()


async def test_a_correct_figure_computed_after_the_check_keeps_the_first_answer(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """The model computes the flagged total with a tool, then answers with the same total: the
    first answer is the run's."""
    turns: list[Any] = [
        ("priced", {"floor": 400}),
        MARKDOWN,
        ("execute", {"command": "python3 -c 'print(1250.40 + 980.15 + 1515.30 + 402.65)'"}),
        "It is £4,148.50.",
    ]
    model = ScriptedChatModel(turns=turns)
    agent = harness.wrap(
        ReAct(model=model, tools=[priced], system_prompt="You list the catalogue."),
        id="figures-computed",
        hooks=[spending := Spending()],
    )
    done = await agent.run("list the SKUs priced £400 or more", user="ada")
    assert done.status is RunStatus.SUCCESS and len(model.seen) == 4
    assert done.answer == MARKDOWN
    assert spending.spent["model_calls"] == 4, spending.spent


async def test_a_flagged_figure_the_second_answer_changes_is_the_runs(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """The path a changed figure takes: the model's total, worked out by hand, is wrong; told
    it has no source — and to keep its answer's format and content — it computes the total
    with a tool and answers again with the computed one, its table whole: that answer is the
    run's. (Whether a model keeps the format is the model's: no code makes it.)"""
    wrong = MARKDOWN.replace("£4,148.50", "£4,148.55")  # a sum by hand, a little off
    turns: list[Any] = [
        ("priced", {"floor": 400}),
        wrong,
        ("execute", {"command": "python3 -c 'print(1250.40 + 980.15 + 1515.30 + 402.65)'"}),
        MARKDOWN,  # the computed total, the first answer's table kept
    ]
    model = ScriptedChatModel(turns=turns)
    agent = harness.wrap(
        ReAct(model=model, tools=[priced], system_prompt="You list the catalogue."),
        id="figures-changed",
    )
    done = await agent.run("list the SKUs priced £400 or more", user="ada")
    assert done.status is RunStatus.SUCCESS and len(model.seen) == 4
    assert "4148.55" in told(model, 2) and "a table stays a table" in told(model, 2)
    assert done.answer == MARKDOWN


async def test_a_figure_the_second_answer_corrects_beside_the_flagged_one_is_the_runs(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """The flagged total is stated again unchanged, but the second answer corrects another
    figure the check did not flag (a margin a tool returned, for the wrong SKU): the answers
    do not agree on every figure, so the second, corrected, is the run's."""
    wrong = MARKDOWN.replace("£980.15", "£402.65")  # SKU-00077's margin, backed but wrong here
    turns: list[Any] = [("priced", {"floor": 400}), wrong, MARKDOWN]
    model = ScriptedChatModel(turns=turns)
    agent = harness.wrap(
        ReAct(model=model, tools=[priced], system_prompt="You list the catalogue."),
        id="figures-corrected",
    )
    done = await agent.run("list the SKUs priced £400 or more", user="ada")
    assert done.status is RunStatus.SUCCESS and len(model.seen) == 3
    assert "4148.50" in told(model, 2) and "402.65" not in told(model, 2)
    assert done.answer == MARKDOWN


def test_an_answer_after_the_checks_is_settled_is_the_models_own() -> None:
    """Once the check settled what it sent back (agreed, replaced, or left on a reply of
    neither), a later answer of the run is the model's own: nothing to compare it with."""
    from types import SimpleNamespace

    from trellis.harness import middleware

    runtime = SimpleNamespace(figures_sent_back=None, run_id="run_settled")
    reply: Any = object()
    assert middleware._agreed(runtime, reply, "In all £1,234.") is reply  # type: ignore[arg-type]
    assert runtime.figures_sent_back is None


#: What the model gives where the provider refused it (Anthropic's ``stop_reason="refusal"``):
#: the text it streamed before, and a refusal block in its content.
REFUSED: Final = AIMessage(
    content="I'm confident in the arithmetic. I need to correct",
    response_metadata={
        "model_provider": "anthropic",
        "stop_reason": "refusal",
        "stop_details": {"type": "refusal", "category": "reasoning_extraction"},
    },
)


@pytest.mark.parametrize("framework", ["react", "create_agent"])
async def test_a_refusal_after_the_answer_was_sent_back_leaves_the_first_answer(
    harness: Harness, boxes: FakeSandboxes, framework: str
) -> None:
    """The model computes the figures it was told have no source, then the provider refuses
    its next answer: the run's answer is the first, said so (a ``refused`` warning). Deep
    Agents (``ReAct`` is built on it) raises the refusal (``ModelRefusalError``, its
    ``ModelRefusalMiddleware``): the run ended ERROR with no answer (deepagents cxC advscen-01
    turn 4). A ``create_agent`` graph returns it as the reply, a refusal block beside the
    fragment streamed before: that fragment was the run's answer."""
    first = "East would need about £188,000 to match, and 1.0355 times its margin."
    turns: list[Any] = [
        ("sales", {"region": "all"}),
        first,
        ("execute", {"command": "python3 -c 'print(157733.89 + 216700)'"}),
        REFUSED,
    ]
    model = ScriptedChatModel(turns=turns)
    if framework == "react":
        target: Any = ReAct(model=model, tools=[sales], system_prompt="You analyse sales.")
    else:
        from langchain.agents import create_agent

        target = create_agent(
            model=model,
            tools=await native_tools(harness, sales, framework="langgraph"),
            system_prompt="You analyse sales.",
            middleware=middleware(),
        )
    agent = harness.wrap(target, id=f"figures-refused-{framework}")
    events = [e async for e in agent.stream("what would east need?", user="ada")]
    done = events[-1]
    assert done.outcome is not None and done.outcome.value == "success", done
    assert done.data["result"] == first and len(model.seen) == 4
    assert FIGURES.partition("{")[0] in told(model, 2)
    assert warned(events).count("refused") == 1


async def test_a_refusal_of_the_re_ask_itself_leaves_the_first_answer(
    harness: Harness, boxes: FakeSandboxes
) -> None:
    """The provider refuses the reply to the re-ask itself: the first answer is the run's."""
    first = "East would need about £188,000."
    model = ScriptedChatModel(turns=[("sales", {"region": "all"}), first, REFUSED])
    agent = harness.wrap(
        ReAct(model=model, tools=[sales], system_prompt="You analyse sales."),
        id="figures-refused-re-ask",
    )
    events = [e async for e in agent.stream("what would east need?", user="ada")]
    done = events[-1]
    assert done.outcome is not None and done.outcome.value == "success", done
    assert done.data["result"] == first and len(model.seen) == 3
    assert warned(events).count("refused") == 1


async def test_a_refusal_with_no_answer_sent_back_ends_the_run_as_the_provider_refused_it(
    harness: Harness,
) -> None:
    """A refusal while the run holds no answer sent back for its figures has no first answer
    to fall back on: it ends the run as the provider refused it (``ModelRefusalError``), with no
    answer and no ``refused`` warning."""
    model = ScriptedChatModel(turns=[REFUSED])
    agent = harness.wrap(
        ReAct(model=model, tools=[sales], system_prompt="You analyse sales."),
        id="refused-first",
    )
    events = [e async for e in agent.stream("what would east need?", user="ada")]
    done = events[-1]
    assert done.outcome is not None and done.outcome.value == "error", done
    assert done.error is not None and done.error.code == "ModelRefusalError", done.error
    assert "result" not in done.data and len(model.seen) == 1
    assert warned(events) == []
