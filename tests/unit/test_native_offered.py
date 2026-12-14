"""What each arm of the round is offered, scanned for duplicates (rule B: a harness helper only
where no framework tool does its job), on a case that declares the team's own ``ask_user``
(``hitl-ask``), scripted (no model, no real CLI):

* an in-process arm: the tools in its model's requests;
* Claude Code: the harness's MCP tools the scripted CLI was given (``--mcp-config``) and the
  built-ins the harness lists less those it turns off (``--disallowedTools``);
* Kimi Code: the harness's MCP tools the scripted ACP agent listed and the built-ins the
  harness lists (``Runtime.offers``) less those its run's config takes off Kimi's list
  (``[tools] disabled``).

The overlaps found are exactly the known ones (``native-features.md`` D1, narrowed: a CLI's
``read_file`` is described for what its own ``Read`` cannot open, every other arm's as before);
no arm is offered a
memory tool (memory off), no CLI the harness's shell, file or search helpers, and no arm two
ask tools: the declared ``ask_user`` is the one ask on every arm, a CLI's own
``AskUserQuestion`` not offered beside it (D2 closed).
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Final

import pytest

from benchmark.cost import complex as cx
from tests.support.native_arms import ARMS, CLIS, run_arm
from tests.unit.test_bench_native import (
    cli_roots,  # noqa: F401 - the fixture
    offline,  # noqa: F401 - the fixture
)
from trellis.harness.tools import results

CASE: Final = "hitl-ask"
#: A framework's own tool and the harness helper that does the same job.
PAIRS: Final = (
    ("Read", "read_file"), ("Read", "query_result"), ("Read", "sandbox_read"),
    ("Write", "sandbox_write"), ("Edit", "sandbox_write"), ("write_file", "sandbox_write"),
    ("read_file", "sandbox_read"), ("Bash", "sandbox_exec"), ("execute", "sandbox_exec"),
    ("AskUserQuestion", "ask_user"), ("CronCreate", "schedule_task"),
    ("ScheduleWakeup", "schedule_task"), ("ToolSearch", "tool_search"),
    ("Agent", "task"), ("Task", "task"), ("TodoWrite", "write_todos"),
    ("TodoList", "write_todos"),
)  # fmt: skip
#: The duplicates known today (finding D1: the harness's readers beside a CLI's Read).
KNOWN: Final = {
    "claude": {("Read", "read_file"), ("Read", "query_result")},
    "kimi": {("Read", "read_file"), ("Read", "query_result")},
}
#: The harness's helpers a CLI never needs: its own shell, files and tool search do the job.
CLI_REPLACED: Final = {"sandbox_exec", "sandbox_read", "sandbox_write", "tool_search"}


def _off_kimis_list() -> set[str]:
    """The built-ins the run's config took off Kimi's list (its user's home's ``[tools]``)."""
    homes = Path(os.environ["XDG_DATA_HOME"]).glob("trellis/kimi/*/config.toml")
    return {n for c in homes for n in tomllib.loads(c.read_text())["tools"]["disabled"]}


async def _offered(arm: str, tmp: Path) -> set[str]:
    trace = cx.Trace()
    row, requests = await run_arm(arm, CASE, tmp, trace=trace)
    assert [t["status"] for t in row["turns"]] == ["SUCCESS"], row["turns"]
    listed = set().union(*trace.offered.values())
    if arm == "claude":
        given = json.loads((tmp / "sessions" / "record.json").read_text())
        served = set(given["tools"])
        off = set((given["disallowed_tools"] or "").split(","))
        assert "AskUserQuestion" in off  # the team's declared ask_user is the one ask
        return served | (listed - served - off)
    if arm == "kimi":
        given = json.loads((tmp / "record.json").read_text())
        served = set().union(*map(set, given["listed"]))
        off = _off_kimis_list()
        assert "AskUserQuestion" in off  # the team's declared ask_user is the one ask
        return served | (listed - served - off)
    named, _ = cx.tools_in(requests)
    return named


@pytest.mark.parametrize("arm", ARMS)
async def test_every_arm_is_offered_no_duplicate_but_the_known_ones(
    arm: str,
    cli_roots: Path,  # noqa: F811 - the fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    described: list[str] = []
    readers = results.readers

    def spied() -> tuple[results.Reader, ...]:
        found = readers()
        described.append(found[0][1])
        return found

    monkeypatch.setattr(results, "readers", spied)
    names = await _offered(arm, cli_roots)
    # read_file: on a CLI, for what its own Read cannot open; elsewhere as it always was
    own = results.READ_FILE_OWN_DESCRIPTION if arm in CLIS else results.READ_FILE_DESCRIPTION
    assert set(described) <= {own}, described
    assert described or arm not in CLIS
    # one ask tool: the declared ask_user, on every arm
    assert {"ask_user", "stock_level", "schedule_task", "list_runs"} <= names, sorted(names)
    assert "AskUserQuestion" not in names, sorted(names)
    found = {(a, b) for a, b in PAIRS if a in names and b in names}
    assert found == KNOWN.get(arm, set()), sorted(found)
    # memory off: none of the memory service's tools (``clients/memory.py``: ``memory_*``)
    assert not [n for n in names if n.startswith("memory_") or "memor" in n.lower()], names
    # the shell: the framework's own where it has one, else the harness's (rule B)
    shell = {"react": "execute", "react-deep": "execute", "deepagents": "execute",
             "langgraph": "sandbox_exec", "graph": "sandbox_exec", "openai": "sandbox_exec",
             "claude": "Bash", "kimi": "Bash", "openai-sandbox": "exec_command"}[arm]  # fmt: skip
    assert shell in names, sorted(names)
    if arm in CLIS:
        assert not names & CLI_REPLACED, sorted(names & CLI_REPLACED)
        assert {"Read", "Bash"} <= names  # its own, the replacing ones
        assert not {"CronCreate", "ScheduleWakeup"} & names  # the harness's schedules instead
