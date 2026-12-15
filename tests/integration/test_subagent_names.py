"""H17: a sub-agent's kept results reach its parent (``subagents._kept_up``) under the names
the sub-agent was told them by, which cannot be another table's in the parent: a sub-agent run
names its tables with a prefix of its own (its agent and which of the parent's sub-agent runs
it is), decided as it starts. The name a child reports resolves in its parent to the child's
rows — never to a table of the parent's own, of another child, or of a run of the same agent."""

from __future__ import annotations

import json
from typing import Any

from trellis import Harness, Runtime
from trellis.contracts import RunStatus
from trellis.harness.tools import query, results, shown


def rows(owner: str, n: int) -> str:
    """A result of ``owner``'s ``n``-th query: rows that say whose they are."""
    return json.dumps([{"owner": owner, "n": n, "i": i, "pad": "x" * 60} for i in range(30)])


def kept(agent: Runtime, owner: str, count: int) -> list[str]:
    """``count`` query results kept in ``agent``'s run, as ``query_result`` keeps them."""
    return [str(results.keep(rows(owner, n), tool=query.QUERY_RESULT)) for n in range(1, count + 1)]


def owner_of(agent: Runtime, name: str) -> str | None:
    """Whose rows the table ``name`` holds in ``agent``'s run; ``None``: no such table."""
    by_name = {v: k for k, v in query.tables(agent).items()}
    if name not in by_name:
        return None
    return json.loads(query.saved(agent)[by_name[name]])[0]["owner"]


async def test_a_childs_table_names_name_its_rows_in_the_parent(harness: Harness) -> None:
    told: dict[str, Any] = {}

    async def analyst(input: str, agent: Runtime) -> str:
        paths = kept(agent, f"child-{input}", 4)
        return query.tables(agent)[paths[-1]]  # the name of its 4th, as its stub said it

    child = harness.wrap(analyst, id="analyst")

    async def nested(input: str, agent: Runtime) -> str:
        kept(agent, "middle", 2)
        inner = await child.run("inner", user=agent.user)
        return str(inner.answer)

    async def lead(input: str, agent: Runtime) -> str:
        kept(agent, "lead", 4)
        told["a"] = str((await child.run("a", user=agent.user)).answer)
        told["b"] = str((await child.run("b", user=agent.user)).answer)  # the same agent again
        told["n"] = str((await harness.wrap(nested, id="nested").run("x", user=agent.user)).answer)
        told["owners"] = {k: owner_of(agent, told[k]) for k in ("a", "b", "n")}
        told["mine"] = owner_of(agent, "query_result_4")
        return "ok"

    result = await harness.wrap(lead, id="lead").run("go", user="ada", thread="t-1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert len({told["a"], told["b"], told["n"]}) == 3, told
    assert told["owners"] == {"a": "child-a", "b": "child-b", "n": "child-inner"}, told
    assert told["mine"] == "lead"  # the parent's own names are its own, as before


async def test_a_top_level_runs_table_names_are_as_before(harness: Harness) -> None:
    names: list[str] = []

    async def alone(input: str, agent: Runtime) -> str:
        paths = kept(agent, "me", 3)
        names.extend(query.tables(agent)[p] for p in paths)
        return "ok"

    await harness.wrap(alone, id="alone").run("go", user="ada")
    assert names == ["query_result", "query_result_2", "query_result_3"]


async def test_an_earlier_turns_table_names_stay_its_own_in_a_later_turn(harness: Harness) -> None:
    """Between turns of a conversation: the names an earlier turn's results had stay theirs
    (its results are named first), and this turn's own take the next ones — the same name
    never meaning another turn's rows."""
    seen: dict[str, Any] = {}

    async def turn(input: str, agent: Runtime) -> str:
        await query.load(agent)  # the conversation's earlier results, by reference
        paths = kept(agent, input, 2)
        seen[input] = [query.tables(agent)[p] for p in paths]
        seen[f"{input}-owners"] = {
            n: owner_of(agent, n) for n in ("query_result", "query_result_2")
        }
        return "ok"

    agent = harness.wrap(turn, id="turns")
    for said in ("first", "second"):
        result = await agent.run(said, user="ada", thread="t-turns")
        assert result.status is RunStatus.SUCCESS, result.error
    assert seen["first"] == ["query_result", "query_result_2"]
    assert seen["second"] == ["query_result_3", "query_result_4"]
    assert seen["second-owners"] == {"query_result": "first", "query_result_2": "first"}


async def test_a_childs_table_keeps_its_name_in_its_parent_after_the_parent_ends(
    harness: Harness,
) -> None:
    """H21b: once the parent run has ended, the route that pages a result (``shown.told_base``,
    ``shown.named_table``) still knows the child's table by the name the child told — the one
    a binding of the parent's took — not by a name of the parent's numbering."""
    told: dict[str, str] = {}

    async def analyst(input: str, agent: Runtime) -> str:
        (path,) = kept(agent, "child", 1)
        told["path"] = path
        return query.tables(agent)[path]

    child = harness.wrap(analyst, id="analyst")

    async def lead(input: str, agent: Runtime) -> str:
        told["name"] = str((await child.run("a", user=agent.user)).answer)
        return "ok"

    result = await harness.wrap(lead, id="lead").run("go", user="ada", thread="t-ended")
    assert result.status is RunStatus.SUCCESS, result.error
    record = await harness.runs.get(result.run_id)
    assert record is not None
    ref = told["path"].removeprefix(f"{results.PREFIX}/")
    assert await shown.told_base(harness, record, ref) == told["name"] == "analyst_1_query_result"


async def test_a_child_runs_prefix_is_the_same_when_asked_again(harness: Harness) -> None:
    """``subagents._prefix``: a child run's prefix is decided once, by its run id — asked
    again (its resume), the same; another run of the same agent the next one."""
    from types import SimpleNamespace

    from trellis.harness import subagents
    from trellis.harness.journal import Journal

    parent = Journal()
    agent = SimpleNamespace(id="analyst")
    first, second = SimpleNamespace(run_id="run_a"), SimpleNamespace(run_id="run_b")
    said = [subagents._prefix(parent, agent, r) for r in (first, second, first)]  # type: ignore[arg-type]
    assert said == ["analyst_1", "analyst_2", "analyst_1"]
