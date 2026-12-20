"""Every cross-arm table of the tests names the nine arms (:data:`tests.support.adapters.NINE`),
or says in :data:`EXCLUDED` why one is not in it: a missing arm is a reviewed decision, never an
omission. A reason is a fact about that arm's framework (file:line), a fault reported, or an
open gap (``GAP:``) — each one listed, the only places the nine are not tested alike."""

from __future__ import annotations

import importlib
import re
from typing import Any, Final

import pytest

from tests.support.adapters import NINE

#: What each table calls an arm, where it is not the arm's own name (a name that is none of the
#: nine — the function target, ``create_agent`` given the harness's tools converted once — is a
#: row beside them).
ALIASES: Final = {
    "openai_agents": "openai",
    "claude_agent_sdk": "claude",
    "react_deep": "react-deep",
    "react_da": "react-deep",
    "react_deepagents": "react-deep",
    "openai-sandbox-agent": "openai-sandbox",
    "create_agent": "middleware",
}
#: Each cross-arm table: ``module:attribute`` — and, for the benchmark's arms, its own name for
#: ``create_agent`` with ``trellis.middleware()`` (``benchmark/cost/complex.py:4975``).
TABLES: Final[dict[str, dict[str, str]]] = {
    "tests.support.adapters:ARMS": {},
    "tests.support.native_arms:ARMS": {"langgraph": "middleware"},
    "tests.integration.test_every_call_decided:EVERY_ARM": {},
    "tests.integration.test_custom_sandbox_arms:BOXED_ARMS": {},
    "tests.integration.test_run_history:KINDS_ARMS": {},
    "tests.integration.test_weekly_skill_compare:ARMS": {},
    "tests.integration.test_fired_runs_everywhere:FRAMEWORKS": {},
    "tests.integration.test_store_life_arms:ARMS": {},
    "tests.integration.test_one_question:FRAMEWORKS": {},
    "tests.integration.test_one_ask:ARMS": {},
    "tests.integration.test_repeated_calls:BRIDGED": {},
    "tests.integration.test_tool_arguments:ADAPTERS": {},
    "tests.integration.test_skills_beside_questions:BUILDS": {},
    "tests.integration.test_run_history:SKILL_ARMS": {},
    "tests.integration.test_react_many_tools:FITTED": {},
    "tests.integration.test_harness_tools_up_front:UP_FRONT": {},
    "tests.integration.test_without_results:NAMES": {},
    "tests.integration.test_without_results:REFUSED": {},
}
_STALL = (
    "its loop is stopped first by StallGuard (src/trellis/harness/middleware.py:3134), which "
    "ReAct and trellis.middleware() add: test_react.py / test_middleware.py stall tests"
)
_LISTING = (
    "the harness moves the context into the question only for a LangGraph agent with its "
    "middleware; this arm's framework puts the skills in its own slot "
    "(src/trellis/harness/skills.py:1386)"
)
_MCP_ARGS = (
    "its calls reach the harness over MCP, whose arguments are an object the SDK parsed "
    "(src/trellis/harness/tools/convert/mcp.py:63): no raw text to be malformed"
)
_SKILL_BOTH = (
    "this test joins two cases, each on every arm in its own test: list_runs(skill=) "
    "(tests/integration/test_run_history.py:1120) and runs' results compared in one query "
    "(tests/integration/test_run_history.py:500, all nine); this table's fixture has its "
    "planned model load the skills with the harness's load_skill, offered only where the "
    "framework has no skills slot of its own (src/trellis/harness/skills.py:1381): this "
    "arm's model reads its skills its framework's way"
)
_UNFITTED = (
    "the window is fitted by the harness's AgentMiddleware FitWindow "
    "(src/trellis/harness/middleware.py:3802), which only ReAct's and trellis.middleware()'s "
    "stack holds (src/trellis/harness/react.py:263), in the model calls it makes; this arm's "
    "framework makes its own model calls with the tools it was given"
)
#: Each table's arms that are not in it, and why.
EXCLUDED: Final[dict[str, dict[str, str]]] = {
    "tests.integration.test_custom_sandbox_arms:BOXED_ARMS": {
        "openai-sandbox": (
            "a SandboxAgent's shell runs on the client its RunConfig gives the SDK, not the "
            "harness's sandbox tools: test_custom_sandbox_arms.py:313 is its own test"
        ),
    },
    "tests.integration.test_repeated_calls:BRIDGED": {
        "react": _STALL,
        "react-deep": _STALL,
        "middleware": _STALL,
    },
    "tests.integration.test_tool_arguments:ADAPTERS": {
        "graph": (
            "LangGraph's tools_condition routes tool_calls alone, never an invalid_tool_call "
            "(langgraph/prebuilt/tool_node.py:1657): the call never reaches a tool"
        ),
        "claude": _MCP_ARGS,
        "kimi": _MCP_ARGS,
    },
    "tests.integration.test_skills_beside_questions:BUILDS": dict.fromkeys(
        ("graph", "deepagents", "openai", "openai-sandbox", "claude", "kimi"), _LISTING
    ),
    "tests.integration.test_react_many_tools:FITTED": dict.fromkeys(
        ("graph", "deepagents", "openai", "openai-sandbox", "claude", "kimi"), _UNFITTED
    ),
    "tests.integration.test_harness_tools_up_front:UP_FRONT": {
        "kimi": (
            "GAP: its stand-in records the MCP servers a session is given and lists none of "
            "their tools (tests/support/fake_acp_agent.py:422): which tools Kimi's model is "
            "shown is Kimi's own, checked only with the real kimi"
        ),
    },
    "tests.integration.test_run_history:SKILL_ARMS": dict.fromkeys(
        ("react", "react-deep", "middleware", "openai", "openai-sandbox", "claude", "kimi"),
        _SKILL_BOTH,
    ),
}


def _names(table: Any) -> list[str]:
    """A table's arm names: a dict's keys, a list's items or their ``pytest.param`` ids/values."""
    found: list[str] = []
    for item in table:
        if hasattr(item, "values") and hasattr(item, "id"):  # a pytest.param
            found.append(str(item.id or item.values[0]))
        else:
            found.append(str(item))
    return found


def arms_of(where: str) -> set[str]:
    module, attribute = where.split(":")
    own = TABLES[where]
    names = _names(getattr(importlib.import_module(module), attribute))
    return {own.get(n, ALIASES.get(n, n)) for n in names} & set(NINE)


@pytest.mark.parametrize("where", TABLES)
def test_a_cross_arm_table_names_every_arm_or_says_why_not(where: str) -> None:
    missing = set(NINE) - arms_of(where)
    excluded = EXCLUDED.get(where, {})
    assert missing == set(excluded), (
        f"{where}: lacks {sorted(missing - set(excluded))} with no reason in EXCLUDED; "
        f"excludes {sorted(set(excluded) - missing)} that it has"
    )
    assert all(re.search(r"\S+\.py:\d+", reason) for reason in excluded.values()), excluded


def test_every_exclusion_is_of_a_table_checked() -> None:
    assert set(EXCLUDED) <= set(TABLES)


def test_an_exclusion_that_names_no_file_and_line_fails_the_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard's own rule, red: a reason for an arm left out that names no ``file:line`` is
    refused, though the arm is indeed left out."""
    where = "tests.integration.test_custom_sandbox_arms:BOXED_ARMS"
    monkeypatch.setitem(EXCLUDED, where, {"openai-sandbox": "its own test, somewhere"})
    with pytest.raises(AssertionError, match="its own test, somewhere"):
        test_a_cross_arm_table_names_every_arm_or_says_why_not(where)
