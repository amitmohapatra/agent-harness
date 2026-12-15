"""A later turn is told the large results its chat's earlier turns kept (H34): one line each —
its path, the tool that returned it, when — so its model can name one in a data reference
(``{"trellis/rows": {"ref": <the path's last part>, ...}}``) without calling the tool again.
Only where the framework does not hold those turns itself (its session, continued, has the
earlier result's note already), only where something was kept, and at most the newest
:data:`past_runs.EARLIER_NOTED`, the rest counted."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final

import pytest

from tests.integration.test_calls_route_cascade import (
    FIXED,
    REGIONS,
    REGIONS_KEY,
    list_regions,
    list_stores,
    regions_ref,
    render_ui,
)
from tests.integration.test_calls_route_cascade import RAN as SHOWN
from tests.integration.test_conversation import forget, requests, told
from tests.support.adapters import BUILDERS, options_of
from tests.support.arm import arm
from tests.support.planned import FINAL
from tests.support.runlog import LoggedRuns
from trellis import Harness, Settings
from trellis.contracts import RunStatus
from trellis.harness.tools import past_runs

#: the targets whose model a test reads (a function has none)
MODELLED: Final = sorted(set(BUILDERS) - {"function"})
#: where the framework continues the session it kept for the conversation's last turn, which
#: holds the earlier result's note itself (``Runtime.continued``): with the setups it does so in
CONTINUED: Final = {"claude_agent_sdk": {"here", "elsewhere"}, "kimi": {"here"}}


class World:
    """Harnesses on one run store and one file store: a turn ``elsewhere`` is another's."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.store, self.seen = tmp, LoggedRuns(), []
        self.made: list[Harness] = []

    def harness(self) -> Harness:
        files = (self.tmp / "files").as_uri()
        made = Harness(config=Settings(files_url=files), runs=self.store)
        self.made.append(made)
        return made

    async def agent(self, h: Harness, framework: str, plan: list[Any]) -> Any:
        # a graph built by hand keeps results only with the harness's readers bound
        bound: dict[str, Any] = {"harness_tools": True} if framework == "graph" else {}
        folder = self.tmp / f"a{len(self.made)}"  # each harness's agent a folder of its own
        folder.mkdir(exist_ok=True)
        target, tools = await BUILDERS[framework](
            h, [list_regions, list_stores, render_ui], folder, plan, seen=self.seen, **bound
        )
        wrapped = h.wrap(target, id=f"later-{framework}", without={"memory"},
                         framework_options=options_of(target))  # fmt: skip
        return arm(wrapped, tools)


@pytest.fixture
async def world(tmp_path: Path) -> AsyncIterator[World]:
    made = World(tmp_path)
    SHOWN.clear()
    yield made
    for h in made.made:
        await h.aclose()


def replan(world: World, agent: Any, plan: list[Any]) -> None:
    """The agent's scripted model given ``plan`` for its next turn (Claude Code's: its CLI's
    script, read as each process starts)."""
    model = world.seen[-1]
    if isinstance(model, Path):
        script = [{"tool": n, "args": a} for n, a in plan] + [{"text": FINAL}]
        agent.target.env["FAKE_CLAUDE_SCRIPT"] = json.dumps(script)
        agent.target.env["FAKE_CLAUDE_TURNS"] = json.dumps([script])
    elif hasattr(model, "plan"):
        model.plan = list(plan)
    else:  # a gateway model's script
        model.script.plan = list(plan)


async def asked(agent: Any, text: str) -> Any:
    result = await agent.run(text, user="ada", thread="t")
    assert result.status is RunStatus.SUCCESS, result.error
    return result


@pytest.mark.host_execution
@pytest.mark.parametrize("setup", ["here", "elsewhere"])
@pytest.mark.parametrize("framework", MODELLED)
async def test_a_later_turn_names_an_earlier_turns_kept_result_in_a_data_reference(
    world: World, framework: str, setup: str
) -> None:
    ref = FIXED.get(framework, REGIONS_KEY)
    # drawn again whether or not the model's request holds the earlier turn's call (a plan
    # counts the results in it): the last drawing is read
    later = [("render_ui", {"payload": {"region": regions_ref(ref)}})] * 2
    h = world.harness()
    agent = await world.agent(h, framework, [("list_regions", {})])
    await asked(agent, "List the regions")
    if setup == "elsewhere":
        agent = await world.agent(world.harness(), framework, later)
    else:
        replan(world, agent, later)
    forget(world.seen)
    await asked(agent, "Draw them again")
    shown = [p for n, p in SHOWN if n == "render_ui"]
    assert [r["region"] for r in shown[-1]["region"]] == REGIONS, SHOWN
    sent = told(world.seen)
    head = past_runs.EARLIER_HEAD.split("(")[1]  # no quote a request escapes
    if setup in CONTINUED.get(framework, ()):  # its session holds the earlier note: not said
        assert head not in sent
    else:
        assert all(r.count(head) == 1 for r in requests(world.seen)), sent  # once a request
        assert f"- /large_tool_results/{ref}: " in sent  # its tool, where the run knows it


@pytest.mark.parametrize("framework", ["react"])
async def test_nothing_is_said_where_nothing_was_kept_and_the_newest_are_said(
    world: World, framework: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn after one that kept nothing is told nothing of it; past the cap, the newest are
    said and the rest counted."""
    agent = await world.agent(world.harness(), framework, [])
    await asked(agent, "Hello")
    forget(world.seen)
    await asked(agent, "Hello again")
    assert past_runs.EARLIER_HEAD.split("(")[1] not in told(world.seen)
    monkeypatch.setattr(past_runs, "EARLIER_NOTED", 1)
    replan(world, agent, [("list_stores", {"region": "R01"}), ("list_stores", {"region": "R02"})])
    await asked(agent, "List them")
    replan(world, agent, [])
    forget(world.seen)
    await asked(agent, "And now?")
    sent = told(world.seen)
    (last,) = requests(world.seen)[-1:]
    assert last.count("- /large_tool_results/") == 1 and "- and 1 more" in last, sent
