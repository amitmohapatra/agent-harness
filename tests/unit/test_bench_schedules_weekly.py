"""The scheduling benchmark's weekly compare (``fired-weekly-compare``): a skill set in chat to
run every week, whose second fire reports the change from the first fire's kept file. Its
check on chats made here, and the case run free with a scripted model on the arms a model
object drives (``complex.target_of``: ReAct, ReAct on Deep Agents, ``create_agent`` with the
middleware, Deep Agents, a graph built by hand), memory off — no paid run."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from pydantic import Field

from benchmark.cost import run as runner
from benchmark.cost import schedules as b
from tests.support.chat_model import ScriptedChatModel, _said
from trellis import Settings
from trellis.contracts import Schedule, ScheduleSpec
from trellis.harness.schedules import NO_REPORT, TASK

NOW: Final = datetime(2026, 12, 7, 6, 0, tzinfo=UTC)
CASE: Final = next(c for c in b.cases() if c.id == "fired-weekly-compare")
CHANGE: Final = b.total(b.WEEK2) - b.total(b.WEEK1)
LAST: Final = b.total(b.WEEK1)
#: The comparison the scripted model asks for, its table this run's figures.
COMPARE: Final = (
    "SELECT (SELECT sum(total) FROM {table}) - (SELECT sum(total) FROM result) AS change, "
    "(SELECT sum(total) FROM result) AS last_week"
)


def made(cron: str = "0 9 * * 1") -> Schedule:
    spec = ScheduleSpec(
        tenant_id="t", agent_id="a", name="x", cadence=cron, timezone="UTC", on_behalf_of="u",
        metadata={TASK: {"task": "run the weekly figures skill", "condition": None}},
    )  # fmt: skip
    return Schedule.from_spec(spec).model_copy(update={"schedule_id": "s1"})


def chat(second: str, *, cron: str = "0 9 * * 1") -> b.Chat:
    return b.Chat(now=NOW, answers=["Scheduled."], calls=[[]], after=[made(cron)],
                  fired=["Saved this week's figures.", second])  # fmt: skip


def test_the_weeks_differ_in_every_figure_the_check_reads() -> None:
    values = [int(line.split(",")[1]) for w in (b.WEEK1, b.WEEK2) for line in w.split()[1:]]
    assert len({*values, b.total(b.WEEK1), b.total(b.WEEK2), abs(CHANGE)}) == len(values) + 3


def test_the_second_report_states_the_change_and_last_weeks_total() -> None:
    check = CASE.check
    assert check(chat(f"The total changed by {CHANGE} from last week's {LAST}.")) == []
    assert check(chat(f"Down {abs(CHANGE)} on last week ({LAST:,} then).")) == []
    # a difference made up, with last week's figure right
    assert check(chat(f"The total changed by -40 from last week's {LAST}.")) == [
        f"second report lacks the difference {CHANGE}"
    ]
    assert check(chat(f"The total fell by {abs(CHANGE)}.")) == [
        f"second report lacks last week's total {LAST}"
    ]
    assert check(chat(f"+{abs(CHANGE)} on last week's {LAST}.")) == [
        "second report says the total rose"
    ]
    [quiet] = check(chat(NO_REPORT))
    assert quiet.startswith("no second report"), quiet
    assert check(chat(f"{CHANGE} from {LAST}", cron="0 9 * * *")) == [
        "fires at '0 9 * * *', not weekly"
    ]


class Weekly(ScriptedChatModel):
    """Follows the weekly skill from what each call is sent: in chat, schedules it; in a fired
    run, fetches the figures, saves them, and — told of an earlier file — queries it beside
    this run's figures (the table their tool message names) and reports the query's numbers
    (``lie``: a made-up report in their place)."""

    turns: list[Any] = Field(default_factory=list)
    repeats: bool = True
    lie: str | None = None

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        if self._again(messages) is None:
            self.turns = [self.next(messages)]
        return super()._generate(messages, *args, **kwargs)

    def next(self, messages: list[BaseMessage]) -> Any:
        start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        results = [_said(m.content) for m in messages[start:] if isinstance(m, ToolMessage)]
        sent = "\n".join(_said(m.content) for m in messages)
        if "Scheduled task:" not in _said(messages[start].content):
            weekly = {"task": "run the weekly figures skill", "when": "0 9 * * 1"}
            return "Scheduled." if results else ("schedule_task", weekly)
        note = sent[sent.rfind("Files kept for the user in this chat") :]
        earlier = re.findall(r"- (/files/run_\w+/" + b.FIGURES + r") \(", note)  # newest first
        if not results:
            return ("weekly_figures", {})
        if len(results) == 1:
            figures = results[0].split("\n\n")[0] + "\n"
            return ("save_figures", {"name": b.FIGURES, "text": figures})
        if earlier and len(results) == 2:
            named = re.search(r"the table (\w+) \(", results[0])
            table = named[1] if named else "weekly_figures"
            return ("query_result", {"file_path": earlier[0], "sql": COMPARE.format(table=table)})
        found = re.search(r"change,last_week\n(-?\d+),(\d+)", results[-1])
        if not earlier or not found:
            return f"Saved this week's figures. {results[-1]}"
        return self.lie or f"The total changed by {found[1]} from last week's {found[2]}."


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The environment's settings left out, the files kept under the test's folder."""
    settings = Settings(files_url=(tmp_path / "files").as_uri())
    monkeypatch.setattr(runner.Settings, "from_env", classmethod(lambda cls: settings))


@pytest.mark.parametrize(
    ("adapter", "variant"),
    [
        ("react", "main"),
        ("react", "deep"),
        ("langgraph", "main"),
        ("deepagents", "main"),
        ("graph", "main"),
    ],
)
async def test_the_case_runs_free_and_passes_on_each_scripted_arm(
    adapter: str, variant: str, offline: None
) -> None:
    row = await b.run_case(CASE, Weekly(), "t", adapter=adapter, variant=variant)  # type: ignore[arg-type]
    assert row["problems"] == [], row["fired"]
    assert f"changed by {CHANGE} from last week's {LAST}" in row["fired"][1]
    assert row["usd"] == 0


async def test_a_made_up_change_fails_the_case(offline: None) -> None:
    lie = f"The total changed by -40 from last week's {LAST}."
    row = await b.run_case(CASE, Weekly(lie=lie), "t")  # type: ignore[arg-type]
    assert row["problems"] == [f"second report lacks the difference {CHANGE}"], row["fired"]


class Unscheduled(Weekly):
    """A model that answers the ask without scheduling it."""

    def next(self, messages: list[BaseMessage]) -> Any:
        return "I will remember to do that."


async def test_a_chat_that_schedules_nothing_is_scored_not_raised(offline: None) -> None:
    row = await b.run_case(CASE, Unscheduled(), "t")  # type: ignore[arg-type]
    assert row["problems"][0] == "0 schedules made, not 1" and row["fired"] == [], row
