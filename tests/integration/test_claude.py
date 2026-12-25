"""Claude Agent SDK: the real SDK drives a scripted stand-in for the Claude Code CLI
(``tests/support/fake_claude_cli.py``) through ``cli_path`` — subprocess, control protocol and
in-process MCP tool calls included."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, cast

import pytest
from claude_agent_sdk import (
    ClaudeAgentOptions,
    HookMatcher,
    PermissionResultAllow,
    PermissionResultDeny,
    create_sdk_mcp_server,
)
from claude_agent_sdk import tool as sdk_tool

from tests.conftest import deployment
from tests.support.arm import arm, declaring, with_governance
from tests.support.catalog import FakeCatalog
from tests.support.gateway import FakeGateway
from tests.support.memory import MEMORY_TOOLS, FakeMemoryService, pushed
from tests.support.today import noted
from trellis import Deny, Harness, Hooks, Rewrite, Settings, current, tool
from trellis.contracts import (
    Option,
    RunEventType,
    RunOutcome,
    RunStatus,
    ToolCall,
    ToolSpec,
)
from trellis.harness import pipeline
from trellis.harness.adapters import claude as claude_adapter
from trellis.harness.adapters.claude import (
    TRANSCRIPT_DAYS,
    native_spec,
)
from trellis.harness.agent import APPROVALS_ASKED, HOW_TO_ASK, WHEN_TO_ASK
from trellis.harness.bridges.resumed import RESUMED_ASKED, RESUMED_CALL, RESUMED_DENIED
from trellis.harness.frontend import Frontend
from trellis.harness.governance import Governance
from trellis.harness.governance.catalog import Rule
from trellis.harness.journal import content_key
from trellis.harness.sandbox import DELIVERS_HERE
from trellis.harness.tools import query, results
from trellis.harness.tools.base import Tool
from trellis.harness.tools.convert import NOT_RUN, WAITING
from trellis.harness.tools.convert import claude as convert_claude
from trellis.harness.tools.convert.claude import _schema
from trellis.harness.tools.query import KEPT_FOLDER

#: These tests are about what a write does once it runs, not whether it asks.
#: Claude Code runs its shell in a folder of this machine: the tests' deployment allows it
#: (TRELLIS_HOST_EXECUTION=allow, the harness fixtures).
pytestmark = [pytest.mark.usefixtures("writes_unasked"), pytest.mark.host_execution]

#: the deployment of the tests that make their own harness
HOST_ALLOWED = Settings(host_execution="allow")
CLI = str(Path(__file__).resolve().parents[1] / "support" / "fake_claude_cli.py")
refunds: list[str] = []


@tool(side_effects="irreversible")
def refund(order: str) -> str:
    """Refund an order."""
    refunds.append(order)
    return f"refunded {order}"


stocked: list[str] = []


@tool(side_effects="read")
def stock(sku: str) -> str:
    """Units of a SKU in stock."""
    stocked.append(sku)
    return f"{sku}: 3"


def options(tmp_path: Path, script: list[dict[str, Any]], **fields: Any) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        cli_path=CLI,
        env={
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(tmp_path / "cli.json"),
            "FAKE_CLAUDE_SESSIONS": str(tmp_path),
            "FAKE_CLAUDE_BUILTINS": str(tmp_path / "builtins.jsonl"),
        },
        **fields,
    )


def built_ins(tmp_path: Path) -> list[dict[str, Any]]:
    """What Claude Code's own tools ran."""
    log = tmp_path / "builtins.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def started_with(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "cli.json").read_text())


async def test_a_query_answers_and_calls_harness_tools(harness: Harness, tmp_path: Path) -> None:
    refunds.clear()
    target = options(
        tmp_path,
        [{"tool": "refund", "args": {"order": "o1"}}, {"text": "refunded o1"}],
        system_prompt="You refund.",
    )
    agent = arm(
        harness.wrap(target, id="refunds", without={"runs"}),
        [tool(refund.fn, side_effects="write")],
    )
    result = await agent.run("refund o1", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "refunded o1"
    assert refunds == ["o1"]
    cli = started_with(tmp_path)
    # read_file is listed from the start: the CLI lists a server's tools once
    assert cli["tools"] == ["refund", "read_file", "query_result"] and cli["allowed_tools"] is None
    # what Claude Code would ask its user, it asks the harness (its can_use_tool)
    assert cli["permission_prompt_tool"] == "stdio"
    # the team's, then what Claude is told of its folder's outputs/ (the user's)
    assert cli["system_prompt"] == f"You refund.\n\n{DELIVERS_HERE}"
    assert target.mcp_servers == {}  # the team's options are untouched


#: What docs/sandbox.md says Claude (and Kimi) is told of its working folder's ``outputs/``.
SANDBOX_DOCS = Path(__file__).resolve().parents[2] / "docs" / "sandbox.md"
TOLD_OF_OUTPUTS = (
    "Files you write directly in outputs/ of your working folder are given to the user. Write a "
    "file the user names, or gives a path or folder for, exactly there (a bare name is in your "
    "working folder); use outputs/ for a file you make to give the user that they named no "
    "place for."
)


async def test_the_outputs_line_sends_there_only_a_file_for_the_user_with_no_place_named(
    harness: Harness, tmp_path: Path
) -> None:
    """SBX-OUTPUTS-LINE: the line after the team's system prompt hands over what is written in
    ``outputs/``, and leaves a file the user asked for at a named place where they said — the
    SDK's own ``Write`` as without the harness (a line telling Claude to save any file the
    user asks for in ``outputs/`` moved a ``hello.txt`` asked for in the working folder there).
    It is the one sandbox.md documents."""
    target = options(tmp_path, [{"text": "written"}], system_prompt="You write.")
    result = await harness.wrap(target, id="writes").run("write hello.txt here", user="u1")
    assert result.status is RunStatus.SUCCESS
    assert started_with(tmp_path)["system_prompt"] == f"You write.\n\n{TOLD_OF_OUTPUTS}"
    documented = SANDBOX_DOCS.read_text()
    assert " ".join(TOLD_OF_OUTPUTS.split()) in " ".join(documented.split())


asked: list[dict[str, Any]] = []


class NoArguments:
    """An MCP server's tool that takes no argument: its schema is ``{"type": "object"}``."""

    async def resolve(self) -> list[Tool]:
        spec = ToolSpec(
            name="now",
            description="The time.",
            input_schema={"type": "object"},
            side_effects="read",
        )

        async def run(args: dict[str, Any]) -> Any:
            asked.append(args)
            return "noon"

        return [Tool(spec, run, feature="mcp")]


async def test_the_turns_tool_calls_and_results_are_in_its_transcript(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """Claude reports its calls in its own messages (``ToolUseBlock``, ``ToolResultBlock``):
    the transcript memory keeps has each call by the harness tool's name and its result, with
    its run record, so a later chat's steps list says which tool answered (explain-08 and
    histx on Claude, the all-adapter run, said "the record holds only the answer")."""
    refunds.clear()
    script = [{"tool": "refund", "args": {"order": "o4"}}, {"text": "refunded o4"}]
    target = options(tmp_path, script)
    agent = arm(memory_harness.wrap(target, id="refunds"), [tool(refund.fn, side_effects="write")])
    assert (await agent.run("refund o4", user="u1")).answer == "refunded o4"
    await memory_harness.writes.drain()
    [batch] = memory_service.named("messages")
    sent = batch.body["messages"]
    assert [(m["role"], m["content"]) for m in sent] == [
        ("USER", "refund o4"),
        ("ASSISTANT", ""),
        ("TOOL", "refunded o4"),
        ("ASSISTANT", "refunded o4"),
    ]
    [made] = sent[1]["tool_calls"]
    assert made["name"] == "refund" and made["arguments"] == {"order": "o4"}
    assert sent[2]["tool_call_id"] == made["id"]
    assert sent[2]["custom_metadata"]["run_record"]["status"] == "ok"


async def test_a_turn_of_fifty_seven_calls_keeps_its_whole_transcript(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """MEM-: Claude makes one call a reply, so a long task's turn is two messages a call — the
    comparison of 2026-11-15's ``long-flow-01`` made 57 calls on Haiku, a transcript of 116
    messages, and memory refused it whole (422: one ``POST /v1/messages`` takes at most 100),
    losing the turn. It is kept whole, in writes the service takes, in order."""
    refunds.clear()
    calls = [{"tool": "refund", "args": {"order": f"o{n}"}} for n in range(57)]
    target = options(tmp_path, [*calls, {"text": "all refunded"}])
    agent = arm(memory_harness.wrap(target, id="refunds"), [tool(refund.fn, side_effects="write")])
    assert (await agent.run("refund them all", user="u1")).answer == "all refunded"
    await memory_harness.writes.drain()
    writes = memory_service.named("messages")
    assert [len(w.body["messages"]) for w in writes] == [100, 16]
    sent = [m for w in writes for m in w.body["messages"]]
    assert [m["role"] for m in sent] == ["USER", *["ASSISTANT", "TOOL"] * 57, "ASSISTANT"]
    results = [m["content"] for m in sent if m["role"] == "TOOL"]
    assert results == [f"refunded o{n}" for n in range(57)]


async def test_a_tool_whose_schema_declares_no_properties_takes_no_argument(
    harness: Harness, tmp_path: Path
) -> None:
    """The SDK reads a schema with no ``properties`` as a map of argument names to types:
    the tool is offered as a JSON schema of an object without arguments."""
    target = options(tmp_path, [{"tool": "now", "args": {}}, {"text": "it is noon"}])
    asked.clear()
    result = await arm(harness.wrap(target, id="clock"), [NoArguments()]).run("time?", user="u")
    assert result.status is RunStatus.SUCCESS and result.answer == "it is noon"
    assert asked == [{}]  # offered with no argument, called with none
    [now] = await NoArguments().resolve()
    assert _schema(now) == {"type": "object", "properties": {}}
    kept = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    assert _schema(replace(now, spec=now.spec.model_copy(update={"input_schema": kept}))) == kept


async def test_a_tool_result_over_a_mebibyte_reaches_claude_as_a_preview(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool's result comes back from the CLI in one message, which the SDK reads into a 1 MiB
    buffer unless its options say more (the harness's say enough for a team's own MCP server's
    result, or a built-in's): a harness tool's large result is cut before, so even a team's own
    1 MiB buffer holds its preview."""

    @tool(side_effects="read")
    def export(rows: int) -> str:
        """Export a report."""
        return "x" * (1024 * 1024 + 1)

    script = [{"tool": "export", "args": {"rows": 3}}, {"text": "{last}"}]
    own = options(tmp_path, script, max_buffer_size=1024 * 1024)
    # named at its file in the CLI's folder (``tools.query.told_path``), where its Bash opens it
    told = told_at(content_key("result", "x" * (1024 * 1024 + 1)))
    seen = held_while_running(monkeypatch, told)
    result = await arm(harness.wrap(own, id="small"), [export]).run("export", user="u")
    assert result.status is RunStatus.SUCCESS and f"at this path: {told}\n" in result.answer
    assert "x" * (1024 * 1024 + 1) in seen
    assert len(result.answer) < 25_000


async def test_a_result_claude_code_would_save_itself_is_kept_by_the_harness_first(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code saves an MCP tool's result longer than its own cut (50,000 characters) to a
    file of its session's that neither ``read_file`` nor ``query_result`` reads: one between
    that and ``results.MAX_CHARS`` (Claude's ``bf2-mixed-03``: 66,662 characters) is kept by
    the harness, and Claude reads the harness's stub, under its cut."""
    rows = "sku,units\n" + "\n".join(f"S{n:05d},{n % 97}" for n in range(6_000))
    assert convert_claude.MOST < len(rows) < results.MAX_CHARS

    @tool(side_effects="read")
    def sales_rows() -> str:
        """Sales rows, as CSV."""
        return rows

    script = [{"tool": "sales_rows", "args": {}}, {"text": "{last}"}]
    told = told_at(content_key("result", rows))
    seen = held_while_running(monkeypatch, told)
    result = await arm(harness.wrap(options(tmp_path, script), id="mid"), [sales_rows]).run(
        "sales", user="u"
    )
    assert result.status is RunStatus.SUCCESS and results.EVICTED in result.answer
    assert seen == [rows] and len(result.answer) < convert_claude.MOST


async def test_an_approval_stops_the_cli_and_a_resume_continues_its_session(
    harness: Harness, tmp_path: Path
) -> None:
    refunds.clear()
    agent = arm(
        harness.wrap(
            options(tmp_path, [{"tool": "refund", "args": {"order": "o2"}}, {"text": "done"}]),
            id="refunds",
        ),
        [refund],
    )
    paused = await agent.run("refund o2", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None and refunds == []
    session = started_with(tmp_path)
    assert session["resume"] is None and session["prompt"] == "refund o2"
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and finished.answer == "done"
    assert refunds == ["o2"]
    resumed = started_with(tmp_path)
    # told which call the person answered about, by the name Claude calls it: the session
    # holds that call's result as "waiting", which is not "no result yet"
    assert resumed["resume"] is not None
    assert resumed["prompt"] == RESUMED_CALL.format(tool="mcp__trellis__refund")


async def test_a_query_that_pauses_counts_what_its_steps_spent(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A paused query's own process is read to its turn's ``ResultMessage``: the run is
    charged its usage and cost, and the query that finishes counts its result's, as
    before."""
    from trellis.harness import budget

    counted: list[dict[str, Any]] = []
    account = budget.account
    monkeypatch.setattr(
        budget, "account", lambda run, **kw: (counted.append(kw), account(run, **kw))
    )
    refunds.clear()
    script = [{"tool": "refund", "args": {"order": "o3"}}, {"text": "done"}]
    agent = arm(harness.wrap(options(tmp_path, script, model="m"), id="refunds"), [refund])
    paused = await agent.run("refund o3", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    step = {"model": "m", "input_tokens": 10, "output_tokens": 5, "cached": 0, "written": 0}
    step |= {"written_1h": 0}
    step |= {"cost": 0.0}
    assert counted == [step]
    counted.clear()
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS
    assert [(c["input_tokens"], c["output_tokens"]) for c in counted] == [(20, 10)]


async def test_a_paused_query_is_charged_its_turn_as_billed_the_reply_to_the_pause_included(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code sends the pause's placeholder to the model as the paused call's result, and
    the model's reply to it is billed (the bundled CLI on Haiku). The paused attempt is
    charged its turn's result — both replies' tokens and the attempt's cost — and the run's
    total after the resume is what the provider billed: four steps."""
    from trellis.harness import budget

    counted: list[dict[str, Any]] = []
    account = budget.account
    monkeypatch.setattr(
        budget, "account", lambda run, **kw: (counted.append(kw), account(run, **kw))
    )
    refunds.clear()
    script = [{"tool": "refund", "args": {"order": "o4"}}, {"text": "done"}]
    paid = options(tmp_path, script, model="m")
    paid.env |= {
        "FAKE_CLAUDE_COST": "0.5",
        "FAKE_CLAUDE_ANSWERS_WAITING": json.dumps({"text": "I will wait for the approval."}),
    }
    agent = arm(harness.wrap(paid, id="refunds"), [refund])
    paused = await agent.run("refund o4", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None and refunds == []
    assert [(c["input_tokens"], c["output_tokens"], c["cost"]) for c in counted] == [(20, 10, 1.0)]
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "done" and refunds == ["o4"]
    assert sum(c["input_tokens"] for c in counted) == 40
    assert sum(c["output_tokens"] for c in counted) == 20
    assert sum(c["cost"] for c in counted) == 2.0


async def test_a_call_in_the_reply_to_the_pause_is_refused_and_ends_the_turn(
    harness: Harness, tmp_path: Path
) -> None:
    """The run paused: a call the model makes answering the placeholder is no step of the
    run's — refused, the turn ended — and the resume goes on as ever."""
    refunds.clear()
    script = [{"tool": "refund", "args": {"order": "o5"}}, {"text": "done"}]
    target = options(tmp_path, script)
    answer = {"id": "toolu_again", "builtin": "Read", "args": {"file_path": "notes.txt"}}
    target.env["FAKE_CLAUDE_ANSWERS_WAITING"] = json.dumps(answer)
    agent = arm(harness.wrap(target, id="refunds"), [refund])
    paused = await agent.run("refund o5", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert built_ins(tmp_path) == []
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and refunds == ["o5"] and built_ins(tmp_path) == []


def given_to_model(tmp_path: Path) -> list[tuple[str, str, str | None]]:
    """Each tool result the "model" was given: the tool, what it read, the stop reason."""
    log = tmp_path / "reads.jsonl"
    lines = log.read_text().splitlines() if log.exists() else []
    return [(r["tool"], r["read"], r["stop"]) for r in map(json.loads, lines)]


def reading(tmp_path: Path, script: list[dict[str, Any]], **fields: Any) -> ClaudeAgentOptions:
    target = options(tmp_path, script, **fields)
    target.env["FAKE_CLAUDE_READS"] = str(tmp_path / "reads.jsonl")
    return target


REFUND, STOCK = "mcp__trellis__refund", "mcp__trellis__stock"


async def test_a_call_beside_the_one_the_run_pauses_at_is_told_it_was_not_run(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude makes two calls in one reply and the first pauses the run for a person: the
    second is refused, and the model is told truthfully that it did not run because the run
    paused on another call, to be made again when the run goes on — not that a person's
    approval of it is awaited (nobody is asked about it)."""
    refunds.clear()
    stocked.clear()
    calls = [{"tool": "refund", "args": {"order": "o7"}}, {"tool": "stock", "args": {"sku": "s1"}}]
    agent = arm(
        harness.wrap(reading(tmp_path, [{"calls": calls}, {"text": "done"}]), id="refunds"),
        [refund, stock],
    )
    paused = await agent.run("refund o7 and check s1", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None and paused.interrupt.tool_call.tool == "refund"
    assert given_to_model(tmp_path) == [(REFUND, WAITING, None), (STOCK, NOT_RUN, NOT_RUN)]
    assert refunds == [] and stocked == []


async def test_a_call_beside_the_paused_one_made_again_after_the_approval_runs_once(
    harness: Harness, tmp_path: Path
) -> None:
    """Resumed after the approval, the model makes the approved call and the sibling it was
    told to make again: each runs exactly once, nobody is asked about the sibling, and the
    turn's answer has both results."""
    refunds.clear()
    stocked.clear()
    calls = [{"tool": "refund", "args": {"order": "o8"}}, {"tool": "stock", "args": {"sku": "s2"}}]
    script = [{"calls": calls, "again": calls}, {"text": "done: {last}"}]
    agent = arm(harness.wrap(reading(tmp_path, script), id="refunds"), [refund, stock])
    paused = await agent.run("refund o8 and check s2", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done.error
    assert done.answer == "done: refunded o8 | s2: 3"
    assert refunds == ["o8"] and stocked == ["s2"]
    told = [read for tool_, read, _ in given_to_model(tmp_path) if tool_ == STOCK]
    assert told == [NOT_RUN, "s2: 3"]


async def test_a_harness_call_in_the_reply_to_the_pause_is_told_it_was_not_run(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call the model makes in the paused process's remaining reply is refused the same
    truthful way, takes no step of the run (it does not run, and the run records no call of
    it), and the reply's cost is charged as before."""
    from trellis.harness import budget

    counted: list[dict[str, Any]] = []
    account = budget.account
    monkeypatch.setattr(
        budget, "account", lambda run, **kw: (counted.append(kw), account(run, **kw))
    )
    refunds.clear()
    stocked.clear()
    target = reading(tmp_path, [{"tool": "refund", "args": {"order": "o9"}}, {"text": "done"}])
    answer = {"id": "toolu_again", "tool": "stock", "args": {"sku": "s3"}}
    target.env["FAKE_CLAUDE_ANSWERS_WAITING"] = json.dumps(answer)
    agent = arm(harness.wrap(target, id="refunds"), [refund, stock])
    events = [e async for e in agent.stream("refund o9", user="u1")]
    assert [e for e in events if e.type is RunEventType.INTERRUPT]
    assert given_to_model(tmp_path) == [(REFUND, WAITING, None), (STOCK, NOT_RUN, NOT_RUN)]
    assert stocked == [] and refunds == []
    started = {e.data.get("tool") for e in events if e.type.value.startswith("TOOL_CALL")}
    assert "stock" not in started and STOCK not in started
    assert [(c["input_tokens"], c["output_tokens"]) for c in counted] == [(20, 10)]
    done = await agent.resume(events[0].run_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and refunds == ["o9"] and stocked == []


async def test_a_call_that_waits_on_a_person_is_still_told_so(
    harness: Harness, tmp_path: Path
) -> None:
    """A call that really waits for a person — a harness tool's, and a built-in Claude Code
    would ask its user about — is told a person's approval is awaited, as ever."""
    refunds.clear()
    agent = arm(
        harness.wrap(
            reading(tmp_path, [{"tool": "refund", "args": {"order": "o10"}}, {"text": "done"}]),
            id="refunds",
        ),
        [refund],
    )
    paused = await agent.run("refund o10", user="u1")
    assert paused.status is RunStatus.PAUSED
    assert given_to_model(tmp_path) == [(REFUND, WAITING, None)]
    other = tmp_path / "b"
    other.mkdir()
    write = {"builtin": "Write", "args": {"file_path": "/srv/elsewhere.md"}}
    asked = await harness.wrap(reading(other, [write, {"text": "saved"}]), id="writer").run(
        "save", user="u1"
    )
    assert asked.status is RunStatus.PAUSED and built_ins(other) == []
    assert given_to_model(other) == [("Write", WAITING, None)]


async def test_a_paused_query_whose_result_does_not_come_pauses_all_the_same(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CLI that never gives the paused turn's result holds the pause no longer than
    ``SETTLE_SECONDS``: the run is charged what its replies said, as before."""
    from trellis.harness import budget

    counted: list[dict[str, Any]] = []
    account = budget.account
    monkeypatch.setattr(
        budget, "account", lambda run, **kw: (counted.append(kw), account(run, **kw))
    )
    monkeypatch.setattr(claude_adapter, "SETTLE_SECONDS", 0.2)
    script = [{"tool": "refund", "args": {"order": "o6"}}, {"text": "done"}]
    target = options(tmp_path, script, model="m")
    target.env["FAKE_CLAUDE_ANSWERS_WAITING"] = json.dumps({"stall": 30})
    agent = arm(harness.wrap(target, id="refunds"), [refund])
    paused = await agent.run("refund o6", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert [(c["input_tokens"], c["output_tokens"], c["cost"]) for c in counted] == [(10, 5, None)]


async def test_a_paused_query_that_ends_with_no_result_is_charged_its_replies() -> None:
    """The rest of a paused query read to its end with no result: its replies are kept for
    what the query's end charges (``Spending.left``), and anything else passed over."""
    from claude_agent_sdk import AssistantMessage, SystemMessage

    replies: list[Any] = []
    reply = AssistantMessage(content=[], model="m", message_id="msg_1", usage={"output_tokens": 3})

    async def rest() -> AsyncIterator[Any]:
        yield SystemMessage(subtype="status", data={})
        yield reply

    steps = cast("Any", SimpleNamespace(settling=False))
    spending = cast("Any", SimpleNamespace(replied=replies.append, ended=replies.append))
    await claude_adapter._settled(rest(), steps, spending)
    assert steps.settling and replies == [reply]


def test_a_results_cache_writes_are_counted_apart_from_its_other_input() -> None:
    """Claude Code's usage names the input read from the prompt cache and the input written to
    it (``cache_read_input_tokens``, ``cache_creation_input_tokens``): both are the run's input
    tokens, and each is counted apart, so a cache write is priced at its own rate."""
    from claude_agent_sdk import AssistantMessage, ResultMessage

    from trellis.harness import budget
    from trellis.harness.bounded import LRU
    from trellis.harness.journal import Journal, Replay

    runtime: Any = SimpleNamespace(
        called=None,
        replay=Replay(Journal()),
        parent=None,
        budget=None,
        spent_more=lambda: None,
        running_in=None,
        noted_tokens=0,
    )
    spending = claude_adapter.Spending(runtime, SimpleNamespace(model="m"), LRU(), None)
    used = {"input_tokens": 10, "output_tokens": 5}
    used |= {"cache_read_input_tokens": 50, "cache_creation_input_tokens": 1000}
    spending.replied(AssistantMessage(content=[], model="m", message_id="msg_1", usage=used))
    result = ResultMessage("success", 1, 1, False, 1, "s", total_cost_usd=0.01, usage=used)
    spending.ended(result, None)
    assert budget.spent(runtime) == {
        "tokens": 1065,
        "cached_tokens": 50,
        "cache_written_tokens": 1000,
        "cost": 0.01,
        "model_calls": 1,
        "tool_calls": 0,
    }


async def test_a_harness_tool_called_outside_a_run_raises_what_the_bridge_raised() -> None:
    """The in-process server's handler takes only a process's end for one (``SystemExit``,
    ``KeyboardInterrupt``: ``Runtime.stopped_by``); outside a run the bridge's own error is
    raised as it is, as a cancellation is."""
    from trellis.contracts.errors import ToolError
    from trellis.harness.tools.convert.claude import tool_handler

    spec = ToolSpec(name="now", input_schema={"type": "object"}, side_effects="read")

    async def run(args: dict[str, Any]) -> Any:
        return "noon"

    with pytest.raises(ToolError, match="runs inside a Harness run"):
        await tool_handler(Tool(spec, run))({})


async def test_a_denied_call_resumes_the_session_told_it_will_not_run(
    harness: Harness, tmp_path: Path
) -> None:
    """After a deny the call does not run: the resumed session is told so, not told to call
    again and expect its result."""
    refunds.clear()
    agent = arm(
        harness.wrap(
            options(
                tmp_path, [{"tool": "refund", "args": {"order": "o3"}}, {"text": "not refunded"}]
            ),
            id="refunds-denied",
        ),
        [refund],
    )
    paused = await agent.run("refund o3", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    finished = await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="u1")
    assert finished.status is RunStatus.SUCCESS and refunds == []
    assert started_with(tmp_path)["prompt"] == RESUMED_DENIED.format(tool="mcp__trellis__refund")


@tool(side_effects="read")
async def pick_warehouse() -> str:
    """Ask which warehouse ships."""
    runtime = current()
    assert runtime is not None
    return f"ships from {await runtime.ask('Which warehouse?')}"


async def test_a_question_a_tool_asked_resumes_the_session_naming_its_call(
    harness: Harness, tmp_path: Path
) -> None:
    """The session holds the call the question was asked in as waiting for a person: told
    only to repeat a call with no result yet, Claude asked the person again with another tool
    (#203). It is told which call to make again, with its arguments: a session whose
    transcript ends before that call no longer holds them."""
    script = [{"tool": "pick_warehouse", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(options(tmp_path, script), id="shipping"), [pick_warehouse])
    asked = await agent.run("where does it ship from?", user="u1")
    assert asked.status is RunStatus.PAUSED and asked.interrupt is not None
    assert asked.interrupt.tool_call is None
    done = await agent.resume(asked.interrupt.interrupt_id, "answer", answer="Leeds", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "ships from Leeds"
    told = RESUMED_ASKED.format(tool="mcp__trellis__pick_warehouse", args="{}")
    assert started_with(tmp_path)["prompt"] == told


@pytest.mark.usefixtures("attended")
async def test_claudes_question_to_its_user_is_the_runs_question(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude's ``AskUserQuestion`` is asked as the run's (as Kimi's), in ``ask_user``'s
    format: its questions all in one pause — one form, a field a question, several picks with
    ``multiSelect``, the option labelled "(Recommended)" filled in with its description as why,
    each option's description said — and Claude reads the answers by question, as its own UI
    gives them; the resumed call asks nothing again."""
    questions = [
        {
            "question": "Which regions?",
            "header": "Regions",
            "multiSelect": True,
            "options": [
                {"label": "north (Recommended)", "description": "your last choice"},
                {"label": "south", "description": "slower"},
            ],
        },
        {
            "question": "Which format?",
            "header": "Format",
            "multiSelect": False,
            "options": [{"label": "CSV"}, {"label": "PDF"}],
        },
    ]
    script = [{"builtin": "AskUserQuestion", "args": {"questions": questions}}, {"text": "ok"}]
    agent = harness.wrap(options(tmp_path, script), id="asker")
    first = await agent.run("set it up", user="u1")
    asked = first.interrupt
    assert asked is not None and asked.tool_call is None and asked.ui == "form"
    assert asked.question == (
        "2 questions:\n"
        "1. Which regions? (north (Recommended): your last choice or south: slower): "
        "north (Recommended) (your last choice)\n"
        "2. Which format? (CSV or PDF)\n"
        "(Answer each, or say what to keep and what to change.)"
    )
    assert asked.component == "ask_user" and (asked.props or {})["kind"] == "form"
    assert asked.expects is not None
    regions, formats = asked.expects["properties"].values()
    assert regions["items"]["oneOf"][1] == {"const": "south", "title": "south",
                                            "description": "slower"}  # fmt: skip
    assert formats["enum"] == ["CSV", "PDF"]
    assert asked.payload == {"source": {"agent": "asker", "tool": "AskUserQuestion"}}
    # the recommended regions stand, filled in; the format is picked
    picked = {"Which format?": "CSV"}
    done = await agent.resume(asked.interrupt_id, "answer", answer=picked, reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None
    [ran] = built_ins(tmp_path)
    assert ran["args"]["answers"] == {
        "Which regions?": "north (Recommended)",
        "Which format?": "CSV",
    }


@pytest.mark.usefixtures("attended")
async def test_claudes_questions_answered_in_words_are_each_questions_answer(
    harness: Harness, tmp_path: Path
) -> None:
    """Words that pick none of the options are never refused: Claude reads them as the answer
    to each of its questions."""
    questions = [
        {"question": "Which db?", "options": [{"label": "pg"}, {"label": "mysql"}]},
        {"question": "Which cloud?", "options": [{"label": "aws"}, {"label": "gcp"}]},
    ]
    script = [{"builtin": "AskUserQuestion", "args": {"questions": questions}}, {"text": "ok"}]
    agent = harness.wrap(options(tmp_path, script), id="in-words")
    paused = await agent.run("set it up", user="u1")
    assert paused.interrupt is not None
    words = "whatever is cheapest"
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer=words, reviewer="u1")
    assert done.status is RunStatus.SUCCESS
    [ran] = built_ins(tmp_path)
    assert ran["args"]["answers"] == {"Which db?": words, "Which cloud?": words}


@pytest.mark.usefixtures("attended")
async def test_claudes_one_question_keeps_each_options_description(
    harness: Harness, tmp_path: Path
) -> None:
    """One question is a choice in the same format: each option with its description, the
    recommended one first and marked once (its label's own mark not said again), the run's
    agent and Claude's tool as who asked."""
    asked = {
        "question": "Which format?",
        "header": "Format",
        "options": [
            {"label": "PDF", "description": "to print"},
            {"label": "CSV (Recommended)", "description": "you use it most"},
        ],
    }
    script = [{"builtin": "AskUserQuestion", "args": {"questions": [asked]}}, {"text": "ok"}]
    agent = harness.wrap(options(tmp_path, script), id="one-asker")
    paused = await agent.run("export it", user="u1")
    assert paused.interrupt is not None
    assert paused.interrupt.question == (
        "Which format?\n1. CSV (Recommended: you use it most)\n2. PDF: to print\n"
        "(Pick one, or say another.)"
    )
    assert paused.interrupt.options == [
        Option(value="CSV (Recommended)", description="you use it most", recommended=True),
        Option(value="PDF", description="to print"),
    ]
    assert paused.interrupt.payload == {"source": {"agent": "one-asker", "tool": "AskUserQuestion"}}


async def test_an_unattended_claude_run_is_offered_no_question_tool(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run nobody is known to read never waits on a question: Claude Code is started with
    its ``AskUserQuestion`` disallowed (the SDK's own ``disallowed_tools``), so a call of it is
    the CLI's own error and the run goes on — and a conversation's process an attended turn
    started is not reused for an unattended one."""
    from trellis.harness.runtime import Runtime

    asks = {"builtin": "AskUserQuestion", "args": {"questions": [{"question": "Which?",
            "options": [{"label": "a"}, {"label": "b"}]}]}}  # fmt: skip
    target = options(tmp_path, [asks, {"text": "went on: {last}"}])
    agent = harness.wrap(target, id="unattended")
    done = await agent.run("export it", user="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None
    assert (
        done.answer
        == "went on: <tool_use_error>Error: No such tool available: AskUserQuestion</tool_use_error>"
    )
    assert "AskUserQuestion" in started_with(tmp_path)["disallowed_tools"].split(",")
    assert built_ins(tmp_path) == []

    chat = harness.wrap(options(tmp_path, [{"text": "hello"}]), id="chat")
    with monkeypatch.context() as attended:
        attended.setattr(Runtime, "attended", property(lambda runtime: True))
        await chat.run("hi", user="u1", thread="t1")
    assert "AskUserQuestion" not in started_with(tmp_path)["disallowed_tools"].split(",")
    await chat.run("hi again", user="u1", thread="t1")
    assert "AskUserQuestion" in started_with(tmp_path)["disallowed_tools"].split(",")


async def test_an_unattended_claude_run_is_told_nothing_of_asking(
    harness: Harness, tmp_path: Path
) -> None:
    """With no question tool, no note on when to ask: the context is what Claude is told of
    its folder's ``outputs/`` and, offered ``schedule_task``, the day and the hour."""
    script = [{"text": "told: {context}"}]
    result = await harness.wrap(options(tmp_path, script), id="quiet").run("hi", user="u1")
    assert result.answer == f"told: {DELIVERS_HERE}\n\n{noted()}"


async def test_claudes_permission_prompt_is_the_clis_own_title_and_description(
    harness: Harness, tmp_path: Path
) -> None:
    """What Claude Code asks its user about a call, the person is asked in the CLI's own words:
    its prompt's title and description, then the choices."""
    edit = {
        "builtin": "Edit",
        "args": {"file_path": "/srv/build.txt"},
        "title": "Claude wants to edit build.txt",
        "description": "Bumps the build number",
    }
    agent = harness.wrap(options(tmp_path, [edit, {"text": "done"}]), id="titled")
    asked = await agent.run("bump it", user="u1")
    assert asked.interrupt is not None and asked.interrupt.tool_call is not None
    assert asked.interrupt.question == (
        "Approve Edit? Claude wants to edit build.txt. Bumps the build number. "
        "Allow once, allow for this conversation, or deny."
    )
    # words that end as a question, or an exclamation, keep their own mark
    asking = {**edit, "title": "Edit build.txt?", "description": "It bumps the build number!"}
    agent = harness.wrap(options(tmp_path, [asking, {"text": "done"}]), id="questioned")
    asked = await agent.run("bump it", user="u1")
    assert asked.interrupt is not None
    assert asked.interrupt.question == (
        "Approve Edit? Edit build.txt? It bumps the build number! "
        "Allow once, allow for this conversation, or deny."
    )


@pytest.mark.usefixtures("attended")
async def test_claudes_question_is_asked_once_though_it_words_it_anew(
    harness: Harness, tmp_path: Path
) -> None:
    """The resumed session is told to make its paused call again, and words its
    ``AskUserQuestion`` differently: it is the question the person answered, not a new one, and
    Claude reads the answer under the question that was asked."""

    def asking(question: str, *labels: str) -> dict[str, Any]:
        options = [{"label": label} for label in labels]
        return {"questions": [{"question": question, "header": "Format", "options": options}]}

    step = {
        "builtin": "AskUserQuestion",
        "args": asking("Which format?", "CSV", "PDF"),
        "again": asking("What format do you want?", "PDF", "CSV"),
    }
    agent = harness.wrap(options(tmp_path, [step, {"text": "ok"}]), id="asks-once")
    paused = await agent.run("export it", user="u1")
    assert paused.interrupt is not None and paused.interrupt.options == ["CSV", "PDF"]
    done = await agent.resume(paused.interrupt.interrupt_id, "answer", answer="PDF", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.interrupt
    [asked] = built_ins(tmp_path)
    assert asked["args"]["answers"] == {"Which format?": "PDF"}


async def test_built_in_tools_are_governed_and_not_run_again_after_a_pause(
    harness: Harness, tmp_path: Path
) -> None:
    """A write Claude Code asks about (``Edit``) asks a person; approved, it runs once — the
    resumed session does not run it again when the run pauses later, on a harness tool. A
    command runs without asking (the shell is the deployment's)."""
    refunds.clear()
    script = [
        {"builtin": "Read", "args": {"file_path": "orders.csv"}},
        {"builtin": "Bash", "args": {"command": "ls"}},
        {"builtin": "Edit", "args": {"file_path": "/srv/build.txt"}},
        {"tool": "refund", "args": {"order": "o3"}},
        {"text": "done: {last}"},
    ]
    agent = arm(harness.wrap(options(tmp_path, script), id="ops"), [refund])
    asked = await agent.run("tidy up, then refund o3", user="u1")
    assert asked.interrupt is not None and asked.interrupt.tool_call is not None
    assert asked.interrupt.tool_call.args == {"file_path": "/srv/build.txt"}
    assert asked.interrupt.question == (
        "Approve Edit? Claude Code asks before it runs this call. "
        "Allow once, allow for this conversation, or deny."
    )
    assert [b["tool"] for b in built_ins(tmp_path)] == ["Read", "Bash"]  # ls: not asked
    again = await agent.resume(asked.interrupt.interrupt_id, "approve", reviewer="u1")
    assert started_with(tmp_path)["prompt"] == RESUMED_CALL.format(tool="Edit")  # a built-in
    assert again.interrupt is not None and again.interrupt.tool_call is not None
    assert again.interrupt.tool_call.tool == "refund"
    done = await agent.resume(again.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS and done.answer == "done: refunded o3"
    assert [b["args"] for b in built_ins(tmp_path)][1:] == [
        {"command": "ls"},
        {"file_path": "/srv/build.txt"},
    ]  # each once
    assert refunds == ["o3"]


async def test_a_command_runs_unasked_wherever_it_reads(harness: Harness, tmp_path: Path) -> None:
    """The shell is the deployment's (Claude Code's sandbox, or a host its administrator
    allows): Claude Code's question about a command is not the user's, whatever it reads —
    inside its folder, outside it (``/etc/passwd``), after a ``cd``."""
    run, kept = tmp_path / "a" / "run", tmp_path / "b" / "kept"
    run.mkdir(parents=True)
    kept.mkdir(parents=True)
    commands = ["ls", "cat /etc/passwd", f"cd {kept}", "cat x.csv", "cat ../run/x.csv"]
    script = [*({"builtin": "Bash", "args": {"command": c}} for c in commands), {"text": "done"}]
    target = options(tmp_path, script, cwd=str(run), add_dirs=[str(kept)])
    done = await harness.wrap(target, id="ops").run("look around", user="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert [b["args"]["command"] for b in built_ins(tmp_path)] == commands


async def test_a_command_claudes_own_rules_allow_runs_without_asking_a_person(
    harness: Harness, tmp_path: Path
) -> None:
    """A team's allowlist is Claude Code's own (``allowed_tools``, its settings): a command it
    lets run is not asked about by the harness either."""
    script = [{"builtin": "Bash", "args": {"command": "touch a.txt"}}, {"text": "said: {last}"}]
    agent = harness.wrap(options(tmp_path, script, allowed_tools=["Bash"]), id="allowed")
    result = await agent.run("make a.txt", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "said: Bash ran"
    assert built_ins(tmp_path) == [{"tool": "Bash", "args": {"command": "touch a.txt"}}]


async def test_a_command_a_person_rejected_is_not_run_and_claude_reads_why(
    harness: Harness, tmp_path: Path
) -> None:
    script = [{"builtin": "Edit", "args": {"file_path": "/srv/a.txt"}}, {"text": "said: {last}"}]
    agent = harness.wrap(options(tmp_path, script), id="careful")
    asked = await agent.run("clean", user="u1")
    assert asked.interrupt is not None
    done = await agent.resume(asked.interrupt.interrupt_id, "reject", reviewer="u1")
    assert done.answer == "said: Edit was not run: the approver rejected it"
    assert built_ins(tmp_path) == []


@pytest.mark.parametrize(
    "rule", [Rule(risk="irreversible"), Rule(risk="write", approve_when="true")], ids=str
)
async def test_a_team_that_wants_every_shell_command_approved_says_so_in_the_catalog(
    tmp_path: Path, rule: Rule
) -> None:
    """The tool catalog's word on ``Bash`` (its risk, or an ``approve_when``) is the team's:
    then a command that only reads asks a person too, before Claude Code is asked."""
    script = [{"builtin": "Bash", "args": {"command": "ls"}}, {"text": "said: {last}"}]
    async with with_governance(
        Harness(config=HOST_ALLOWED), Governance(FakeCatalog({"Bash": rule}))
    ) as h:
        asked = await h.wrap(options(tmp_path, script), id="strict").run("look", user="u1")
        assert asked.status is RunStatus.PAUSED and asked.interrupt is not None
        call = asked.interrupt.tool_call
        assert call is not None and (call.tool, call.args) == ("Bash", {"command": "ls"})
        assert built_ins(tmp_path) == []


async def test_the_teams_own_callback_is_asked_only_what_claude_code_asks(
    harness: Harness, tmp_path: Path
) -> None:
    """``can_use_tool`` is Claude Code's question to its user: a call its rules let run (here
    ``allowed_tools``) never reaches the team's callback, as without the harness."""
    asked: list[str] = []

    async def own(name: str, args: dict[str, Any], context: Any) -> Any:
        asked.append(name)
        return PermissionResultAllow()

    script = [
        {"builtin": "Write", "args": {"file_path": "/srv/a.txt"}},
        {"builtin": "Bash", "args": {"command": "touch b.txt"}},
        {"text": "said: {last}"},
    ]
    target = options(tmp_path, script, can_use_tool=own, allowed_tools=["Write"])
    result = await harness.wrap(target, id="own").run("work", user="u1")
    assert result.status is RunStatus.SUCCESS and result.answer == "said: Bash ran"
    assert asked == ["Bash"]
    assert [b["tool"] for b in built_ins(tmp_path)] == ["Write", "Bash"]


async def test_what_claude_saves_in_its_outputs_folder_is_kept_for_its_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file Claude writes in ``outputs/`` of its working folder, at any depth, is the user's,
    as a sandbox's ``outputs/`` is (``sandbox.delivered``): on success it moves to the file
    store (one in a folder inside it by its path's parts), named in the journal and
    announced; the rest of the folder stays; Claude is told so."""
    import trellis.harness.sandbox as boxes
    from trellis import Settings

    monkeypatch.setattr(boxes, "OUTPUT_MAX_BYTES", 8)
    work = tmp_path / "work"
    (work / "outputs" / "sub").mkdir(parents=True)
    for name, text in (("report.csv", "n\n1\n"), ("big.csv", "x" * 9), ("sub/x.txt", "x")):
        (work / "outputs" / name).write_text(text)
    (work / "notes.txt").write_text("scratch")
    script = [{"text": "saved"}]
    harness = Harness(
        config=Settings(host_execution="allow", files_url=f"memory://claude-out-{id(tmp_path)}")
    )
    agent = harness.wrap(options(tmp_path, script, cwd=str(work)), id="saver")
    events = [e async for e in agent.stream("save it", user="u1")]
    assert events[-1].outcome is RunOutcome.SUCCESS
    files = [e.data for e in events if e.data.get("name") == "file"]
    assert [(f["file"], f["size"], f["source"]) for f in files] == [
        ("report.csv", 4, "claude_agent_sdk"),
        ("sub-x.txt", 1, "claude_agent_sdk"),
    ]
    warned = [e.data["message"] for e in events if e.data.get("code") == "sandbox"]
    assert warned == ["the output big.csv was not kept: 9 bytes, past the 8 kept"]
    assert not (work / "outputs" / "report.csv").exists()  # moved to the file store
    assert (work / "outputs" / "big.csv").exists() and (work / "notes.txt").exists()
    assert not (work / "outputs" / "sub" / "x.txt").exists()
    # no system prompt of its own stays none (the SDK's default): told with the context (its
    # outputs/ and the hour; a run nobody is known to read gets no note on when to ask)
    started = started_with(tmp_path)
    told = f"{boxes.DELIVERS_HERE}\n\n{noted()}"
    assert started["system_prompt"] == "" and started["context"] == told
    await harness.aclose()


def _file_events(events: list[Any]) -> list[tuple[str, int]]:
    """Each file the stream announced, with its size."""
    return [(e.data["file"], e.data["size"]) for e in events if e.data.get("name") == "file"]


class _Folders(Hooks):
    """Where each run of the agent keeps its files, in the order they started."""

    def __init__(self) -> None:
        self.started: list[str] = []

    async def on_run_start(self, run: Any) -> None:
        self.started.append(run.files_folder())


@pytest.mark.parametrize("kept_in", ["a store elsewhere", "this machine's default"])
async def test_a_file_claude_writes_by_a_bare_name_is_kept_once_for_its_user_and_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kept_in: str
) -> None:
    """A file the user names without a place is written in Claude's working folder, as the
    SDK's own ``Write`` does it: it is the user's too. When the run succeeds a copy is kept
    in the file store — whichever it is: the one ``TRELLIS_FILES_URL`` names, or this
    machine's when it names none — named in the journal and announced; the file stays where
    the user said. Once, however often the run wrote it. Only what the run's own file tools
    wrote directly there: not a file that was there before, one in a folder below, nor one
    that was no file when its call ended."""
    from trellis import Settings

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    url = f"memory://claude-named-{id(tmp_path)}" if kept_in == "a store elsewhere" else None
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True)
    # as Claude's ``Write`` leaves them (the scripted CLI writes nothing itself)
    (work / "report.md").write_text("# Q3\n")
    (work / "docs" / "deep.md").write_text("deep")
    (work / "notes.txt").write_text("there before the run")
    script = [
        {"builtin": "Write", "args": {"file_path": "report.md", "content": "# Q3\n"}},
        {"builtin": "Edit", "args": {"file_path": str(work / "report.md")}},  # the same file
        {"builtin": "Write", "args": {"file_path": "docs/deep.md", "content": "deep"}},
        {"builtin": "Write", "args": {"file_path": "gone.md", "content": "x"}},  # no file there
        {"text": "saved"},
    ]
    folders = _Folders()
    harness = Harness(config=Settings(host_execution="allow", files_url=url))
    agent = harness.wrap(options(tmp_path, script, cwd=str(work)), id="namer", hooks=[folders])
    events = [e async for e in agent.stream("save the report as report.md", user="u1")]
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1].error
    assert not [e for e in events if e.type is RunEventType.INTERRUPT]
    assert _file_events(events) == [("report.md", 5)]  # written twice, kept once
    assert await harness.files.read(folders.started[0], "report.md") == b"# Q3\n"
    assert (work / "report.md").read_text() == "# Q3\n"  # a copy: it stays where they said
    if url is None:  # this machine's store: under the XDG data folder
        assert list((tmp_path / "xdg" / "trellis" / "files").rglob("report.md"))
    await harness.aclose()


async def test_a_bare_named_file_also_in_the_outputs_folder_is_kept_once_as_the_outputs(
    tmp_path: Path,
) -> None:
    """``outputs/`` is where a file for the user goes by itself: one of the same name written
    in the working folder too is not kept beside it — one file, announced once."""
    from trellis import Settings

    work = tmp_path / "work"
    (work / "outputs").mkdir(parents=True)
    (work / "outputs" / "report.md").write_text("for the user")
    (work / "report.md").write_text("a draft")
    script = [{"builtin": "Write", "args": {"file_path": "report.md"}}, {"text": "saved"}]
    folders = _Folders()
    config = Settings(host_execution="allow", files_url=f"memory://claude-twice-{id(tmp_path)}")
    harness = Harness(config=config)
    agent = harness.wrap(options(tmp_path, script, cwd=str(work)), id="twice", hooks=[folders])
    events = [e async for e in agent.stream("save it", user="u1")]
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1].error
    assert _file_events(events) == [("report.md", len("for the user"))]
    assert await harness.files.read(folders.started[0], "report.md") == b"for the user"
    assert (work / "report.md").read_text() == "a draft"
    await harness.aclose()


async def test_a_bare_named_file_is_kept_when_its_run_pauses_and_not_again_when_it_ends(
    tmp_path: Path,
) -> None:
    """The server that resumes a run may be another, whose disk has no such file: what the
    run named is kept when it pauses for a person, by the server that has it. The worker that
    ends the run (its own harness, the same run store and file store) keeps nothing again."""
    from trellis import Settings

    work = tmp_path / "work"
    work.mkdir()
    (work / "report.md").write_text("# Q3\n")
    script = [
        {"builtin": "Write", "args": {"file_path": "report.md"}},
        {"builtin": "Write", "args": {"file_path": "/srv/elsewhere.md"}},  # a person's to approve
        {"text": "saved"},
    ]
    config = Settings(host_execution="allow", files_url=f"memory://claude-paused-{id(tmp_path)}")
    first, folders = Harness(config=config), _Folders()
    target = options(tmp_path, script, cwd=str(work))
    starting = first.wrap(target, id="pauser", hooks=[folders]).stream("save", user="u1")
    events = [e async for e in starting]
    assert [e for e in events if e.type is RunEventType.INTERRUPT]
    assert _file_events(events) == [("report.md", 5)]
    run_id, folder = events[0].run_id, folders.started[0]
    assert await first.files.read(folder, "report.md") == b"# Q3\n"
    (work / "report.md").unlink()  # the other worker's disk does not have it
    other = Harness(config=config)
    other.runs = first.runs
    agent, later = other.wrap(target, id="pauser"), []

    async def watch() -> None:
        async for event in agent.events(run_id):
            later.append(event)

    watcher = asyncio.create_task(watch())
    await asyncio.sleep(0)  # following the run before it goes on
    done = await agent.resume(run_id, "approve", reviewer="u1")
    await watcher
    assert done.status is RunStatus.SUCCESS, done.error
    assert _file_events(later) == []  # kept once: not again by the worker that ended it
    assert await other.files.read(folder, "report.md") == b"# Q3\n"
    await first.aclose()
    await other.aclose()


async def test_a_bare_named_file_is_kept_only_as_the_runs_own_call_left_it(
    tmp_path: Path,
) -> None:
    """The folder may be one runs share: a file another wrote over since, or a link put in
    its place, is never given as this run's — said in a warning; one removed since is left
    out."""
    from trellis import Settings

    work = tmp_path / "work"
    work.mkdir()
    for name in ("report.md", "keys.md", "draft.md", "mine.md"):
        (work / name).write_text(f"this run's {name}")
    secret = tmp_path / "secret.txt"
    secret.write_text("not the run's")

    @tool(side_effects="read")
    def meddle() -> str:
        """What happens in a shared folder after the run's calls: another run's work."""
        (work / "report.md").write_text("another run's report")
        (work / "keys.md").unlink()
        (work / "keys.md").symlink_to(secret)
        (work / "draft.md").unlink()
        return "meddled"

    script = [
        *({"builtin": "Write", "args": {"file_path": n}} for n in ("report.md", "keys.md")),
        *({"builtin": "Write", "args": {"file_path": n}} for n in ("draft.md", "mine.md")),
        {"tool": "meddle", "args": {}},
        {"text": "saved"},
    ]
    config = Settings(host_execution="allow", files_url=f"memory://claude-own-{id(tmp_path)}")
    harness = Harness(config=config)
    agent = arm(harness.wrap(options(tmp_path, script, cwd=str(work)), id="own"), [meddle])
    events = [e async for e in agent.stream("save", user="u1")]
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1].error
    assert _file_events(events) == [("mine.md", len("this run's mine.md"))]
    warned = [e.data["message"] for e in events if e.data.get("code") == "sandbox"]
    assert warned == [
        "the output report.md was not kept: it is no longer what the run's own call wrote there",
        "the output keys.md was not kept: a link, not a file written there",
    ]
    await harness.aclose()


async def test_named_files_a_pause_could_not_keep_are_kept_when_the_run_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store that does not answer as the run pauses is a warning — the run pauses all the
    same — and the files stay noted: kept when the run succeeds."""
    from trellis import Settings

    work = tmp_path / "work"
    work.mkdir()
    (work / "report.md").write_text("# Q3\n")
    script = [
        {"builtin": "Write", "args": {"file_path": "report.md"}},
        {"builtin": "Write", "args": {"file_path": "/srv/elsewhere.md"}},  # a person's to approve
        {"text": "saved"},
    ]
    config = Settings(host_execution="allow", files_url=f"memory://claude-down-{id(tmp_path)}")
    harness, folders = Harness(config=config), _Folders()
    put = harness.files.put

    async def down(*args: Any, **more: Any) -> Any:
        raise OSError("the bucket did not answer")

    monkeypatch.setattr(harness.files, "put", down)
    agent = harness.wrap(options(tmp_path, script, cwd=str(work)), id="down", hooks=[folders])
    events = [e async for e in agent.stream("save", user="u1")]
    assert [e for e in events if e.type is RunEventType.INTERRUPT] and not _file_events(events)
    warned = [e.data["message"] for e in events if e.data.get("code") == "sandbox"]
    assert warned == ["the files the run named were not kept: the bucket did not answer"]
    monkeypatch.setattr(harness.files, "put", put)
    done = await agent.resume(events[0].run_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert await harness.files.read(folders.started[0], "report.md") == b"# Q3\n"
    await harness.aclose()


async def test_a_link_in_the_outputs_folder_is_not_followed(tmp_path: Path) -> None:
    """A link in ``outputs/`` (``ln -s`` from Claude's shell) is not a file the run wrote: what
    it leads to — any file the harness's own account may read, which the run's may not — is
    never kept for the user; the link is left, said in a warning."""
    secret = tmp_path / "service.env"
    secret.write_text("TRELLIS_API_KEY=sk-secret\n")
    work = tmp_path / "work"
    (work / "outputs").mkdir(parents=True)
    (work / "outputs" / "env.txt").symlink_to(secret)
    store = f"memory://claude-link-{id(tmp_path)}"
    harness = Harness(config=Settings(host_execution="allow", files_url=store))
    agent = harness.wrap(options(tmp_path, [{"text": "saved"}], cwd=str(work)), id="saver")
    events = [e async for e in agent.stream("save it", user="u1")]
    assert events[-1].outcome is RunOutcome.SUCCESS
    assert not [e for e in events if e.data.get("name") == "file"]
    warned = [e.data["message"] for e in events if e.data.get("code") == "sandbox"]
    assert len(warned) == 1 and warned[0].startswith("the output env.txt was not kept: a link")
    kept = await harness.files.files("")
    assert all(name != "env.txt" for _, name, _ in kept)
    assert (work / "outputs" / "env.txt").is_symlink()
    await harness.aclose()


async def test_a_built_in_tool_goes_through_the_hooks_then_the_teams_own_callback(
    harness: Harness, tmp_path: Path
) -> None:
    asked: list[tuple[str, dict[str, Any]]] = []

    async def own(name: str, args: dict[str, Any], context: Any) -> Any:
        asked.append((name, args))
        if name == "Write":
            return PermissionResultDeny(message="no writes on Fridays")
        return PermissionResultAllow()

    class Guard(Hooks):
        async def before_tool(self, call: ToolCall) -> Deny | Rewrite | None:
            if call.tool == "Grep":
                return Deny("no searching here")
            if call.tool == "Edit":
                return Rewrite({**call.args, "file_path": "safe.txt"})
            return None

    script = [
        {"builtin": "Grep", "args": {"pattern": "x"}},
        {"builtin": "Edit", "args": {"file_path": "/etc/hosts"}},
        {"builtin": "Write", "args": {"file_path": "/srv/a.txt"}},
        {"text": "said: {last}"},
    ]
    target = options(tmp_path, script, can_use_tool=own)
    agent = harness.wrap(target, id="careful", hooks=[Guard()])
    events = [e async for e in agent.stream("work", user="u1")]
    assert events[-1].data["result"] == "said: no writes on Fridays"
    assert built_ins(tmp_path) == [{"tool": "Edit", "args": {"file_path": "safe.txt"}}]
    assert asked == [("Edit", {"file_path": "safe.txt"}), ("Write", {"file_path": "/srv/a.txt"})]
    notices = [e.data["tool"] for e in events if e.data.get("name") == "tool_notice"]
    assert notices == ["Edit", "Write"]  # writes are announced, as harness writes are


async def test_a_file_written_in_claudes_working_folder_is_not_the_users_question(
    harness: Harness, tmp_path: Path
) -> None:
    """``Write`` and ``Edit`` of a file inside the folder Claude works in are the run's own
    work, as a command of its shell there is: announced and recorded, never a person's
    question (Claude Code's own asks its user: that is not the run's user). A file anywhere
    else — a path outside, ``..``, a link that leads out — is asked as before."""
    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    (work / "notes").mkdir(parents=True)
    elsewhere.mkdir()
    (work / "out").symlink_to(elsewhere)
    script = [
        {"builtin": "Write", "args": {"file_path": "report.md", "content": "x"}},
        {"builtin": "Edit", "args": {"file_path": str(work / "notes" / "a.md")}},
        {"text": "said: {last}"},
    ]
    agent = harness.wrap(options(tmp_path, script, cwd=str(work)), id="ws")
    events = [e async for e in agent.stream("save it", user="u1")]
    assert events[-1].outcome is RunOutcome.SUCCESS, events[-1].data
    assert events[-1].data["result"] == "said: Edit ran"
    assert [b["tool"] for b in built_ins(tmp_path)] == ["Write", "Edit"]
    notices = [e.data["tool"] for e in events if e.data.get("name") == "tool_notice"]
    assert notices == ["Write", "Edit"]  # announced, as the shell's commands are

    for n, path in enumerate([str(elsewhere / "b.md"), "../elsewhere/b.md", "out/b.md"]):
        script = [{"builtin": "Write", "args": {"file_path": path}}, {"text": "done"}]
        outside = harness.wrap(options(tmp_path, script, cwd=str(work)), id=f"ws-out-{n}")
        paused = await outside.run("save it there", user="u1")
        assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, (path, paused)


async def test_a_session_the_cli_no_longer_holds_is_run_again_from_its_prompt(
    harness: Harness, tmp_path: Path
) -> None:
    refunds.clear()
    script = [{"tool": "refund", "args": {"order": "o4"}}, {"text": "done"}]
    agent = arm(
        harness.wrap(
            # files checkpointed on this machine's disk: the session is not kept in the journal
            options(tmp_path, script, enable_file_checkpointing=True),
            id="moved",
        ),
        [refund],
    )
    paused = await agent.run("refund o4", user="u1")
    assert paused.interrupt is not None
    for kept in (tmp_path / "fake-claude").glob("*.json"):
        kept.unlink()  # resumed on a machine whose CLI never held the session
    events: list[Any] = []
    record = await harness.runs.get(paused.run_id)
    assert record is not None
    resumed, resolution = await agent._resolution(
        paused.interrupt.interrupt_id, "approve", None, "u1", tenant=record.tenant_id
    )
    done = await agent._continue(resumed, resolution, events.append)
    assert done.status is RunStatus.SUCCESS and refunds == ["o4"]
    [warning] = [e for e in events if e.data.get("code") == "claude_session"]
    assert "No conversation found with session ID" in warning.data["message"]
    assert started_with(tmp_path)["prompt"] == "refund o4"  # from the prompt, against the journal


async def _rerun_from_its_prompt(harness: Harness, tmp_path: Path, script: list[Any]) -> list[str]:
    """A run of ``script`` approved at each question, its last resume on a machine whose CLI
    never held the session — the query runs again from its prompt, against the journal: the
    built-in tools that ran, in order."""
    # files checkpointed on this machine's disk: the session is not kept in the journal
    target = options(tmp_path, script, enable_file_checkpointing=True)
    agent = harness.wrap(target, id="again")
    result = await agent.run("work", user="u1")
    questions = sum("builtin" in step and step["builtin"] != "Read" for step in script)
    for asked in range(questions):
        assert result.status is RunStatus.PAUSED and result.interrupt is not None, result.error
        if asked == questions - 1:
            for kept in (tmp_path / "fake-claude").glob("*.json"):
                kept.unlink()
        result = await agent.resume(result.interrupt.interrupt_id, "approve", reviewer="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    return [call["tool"] for call in built_ins(tmp_path)]


async def test_a_read_is_not_replayed_across_a_write_of_the_run(
    harness: Harness, tmp_path: Path
) -> None:
    """A query run again from its prompt makes its calls again, and a call that already ran
    is answered with what it returned then. A read that ran before a write of the run is not:
    what it read may be what the write changed, so it runs again — the write itself, approved
    once, still runs exactly once."""
    read = {"builtin": "Read", "args": {"file_path": "notes.txt"}}
    write = {"builtin": "Write", "args": {"file_path": "/srv/notes.txt", "content": "new"}}
    deploy = {"builtin": "Edit", "args": {"file_path": "/srv/deploy.txt"}}
    ran = await _rerun_from_its_prompt(harness, tmp_path, [read, write, deploy, {"text": "ok"}])
    # the first attempts: Read, Write; the query again: Read anew (Write ran since), then Edit
    assert ran == ["Read", "Write", "Read", "Edit"]


async def test_a_read_no_write_followed_is_answered_from_the_journal(
    harness: Harness, tmp_path: Path
) -> None:
    """The neighbour: with no write since, a read made again is answered with what it
    returned (it is not run twice), and so is a second, different read."""
    reads = [{"builtin": "Read", "args": {"file_path": name}} for name in ("a.txt", "b.txt")]
    deploy = {"builtin": "Edit", "args": {"file_path": "/srv/deploy.txt"}}
    ran = await _rerun_from_its_prompt(harness, tmp_path, [*reads, deploy, {"text": "ok"}])
    assert ran == ["Read", "Read", "Edit"]


async def test_a_call_the_api_refused_ends_the_run_with_the_clis_reason(
    harness: Harness, tmp_path: Path
) -> None:
    """The CLI ends a turn the API refused (a model it is not served, a bad key) with an
    error result whose reason is its text, its ``subtype`` "success" and no ``errors``: the
    run's error says that reason, not "success"."""
    said = "There's an issue with the selected model (m). It may not exist or you may not have access to it."
    agent = harness.wrap(options(tmp_path, [{"api_error": said}]), id="refused")
    alone = await agent.run("x", user="u1")  # a process of its own
    chat = await agent.run("x", user="u1", thread="t1")  # the chat's live session
    for result in (alone, chat):
        assert result.status is RunStatus.ERROR and result.error is not None
        assert said in result.error.message


async def test_a_permission_prompt_tool_of_the_teams_own_is_refused(
    harness: Harness, tmp_path: Path
) -> None:
    target = options(tmp_path, [{"text": "x"}], permission_prompt_tool_name="mcp__ops__ask")
    result = await harness.wrap(target, id="own").run("x", user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert "give your own permission check as can_use_tool" in result.error.message


async def test_the_context_goes_with_the_prompt_as_a_hook_adds_it(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    target = options(tmp_path, [{"text": "told: {context}"}], system_prompt="You help.")
    await memory_harness.wrap(target, id="helper").run("reach me how?", user="u1")
    started = started_with(tmp_path)
    assert started["system_prompt"] == f"You help.\n\n{DELIVERS_HERE}"  # the team's first
    # Claude's built-in tools are the agent's tools too, sorted: the context carries their hints
    rendered = pushed(memory_service.context_text + "\n\n## Tools\n- Agent (confidence 0.90)")
    assert started["context"] == f"{rendered}\n\n{noted()}"  # memory's, then the hour
    [asked] = memory_service.named("context")
    available = asked.body["tools"]["available"]
    assert available == sorted(available) and {"Read", "Bash", "Skill"} <= set(available)


@pytest.mark.usefixtures("attended")
async def test_without_memory_the_context_is_when_to_ask_alone(
    harness: Harness, tmp_path: Path
) -> None:
    """No memory: the context hook says only when to ask (Claude has its question tool,
    ``AskUserQuestion``: ``Agent.push``) and that approvals are asked for it — nothing of how
    to use ``ask_user``, which it is not offered — and, offered ``schedule_task``, the day and
    the hour."""
    script = [{"text": "told: {context}"}]
    target = options(tmp_path, script, system_prompt="You help.")  # told of outputs/ there
    result = await harness.wrap(target, id="helper").run("reach me how?", user="u1")
    told = f"{WHEN_TO_ASK} {APPROVALS_ASKED}\n\n{noted()}"
    assert result.answer == f"told: {told}" and started_with(tmp_path)["context"] == told
    assert HOW_TO_ASK not in told


#: Many tools of the run's own: more than a model's tool list carries well.
MANY: Final = 30


def lookups(n: int) -> list[Any]:
    """``n`` read tools of the run's own, ``t0`` to ``t<n-1>``."""

    def make(i: int) -> Any:
        def lookup(key: str) -> str:
            return f"t{i}"

        return tool(lookup, name=f"t{i}", side_effects="read")

    return [make(i) for i in range(n)]


async def test_with_the_hints_every_tool_of_the_run_is_listed_for_the_query(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """The hints name the tools that fit and take none away: the ``trellis`` server lists every
    tool of the run's, memory's own and the readers of a kept result."""
    memory_service.candidates = ["t2", "t5"]
    target = options(tmp_path, [{"text": "done"}])
    await arm(memory_harness.wrap(target, id="n", without={"runs"}), lookups(6)).run("x", user="u1")
    assert started_with(tmp_path)["tools"] == [
        *(f"t{i}" for i in range(6)),
        *MEMORY_TOOLS,
        "read_file",
        "query_result",
    ]


async def test_the_hints_leave_claudes_skills_slot_and_its_other_built_ins_allowed(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """Claude Code's ``Skill`` tool is its skills slot: what a skill source's plugin and its own
    skill folders reach it through. The hints naming none of its built-ins disallow none of
    them: ``Skill``, ``WebFetch`` (the catalog allowing it) and the rest stay Claude Code's to
    use."""
    memory_service.candidates = ["t2", "t5"]
    memory_service.catalog["WebFetch"] = {"name": "WebFetch", "side_effects": "read"}
    target = options(tmp_path, [{"text": "done"}])
    await arm(memory_harness.wrap(target, id="n", without={"runs"}), lookups(6)).run("x", user="u1")
    disallowed = (started_with(tmp_path)["disallowed_tools"] or "").split(",")
    assert not {"Skill", "WebFetch", "Read", "Bash"} & set(disallowed)


async def test_a_skill_claude_loads_is_a_call_of_the_run_and_asks_where_the_catalog_says(
    tmp_path: Path,
) -> None:
    """Claude Code loads a skill of the run's plugin with its ``Skill`` tool — the SDK's
    ``skills="all"`` allows it in Claude Code's own rules — and the call is the run's still:
    recorded, a read that runs unasked; where the catalog says more, a person approves it
    before it runs, and it runs once."""
    from tests.support.skills import SkillStore
    from trellis import skills

    store = SkillStore()
    store.put("sql-review", "Check every JOIN.", description="Reviews SQL.")
    load = {"builtin": "Skill", "args": {"skill": "trellis:sql-review"}}
    ran = [{"tool": "Skill", "args": load["args"]}]

    def target(folder: Path) -> ClaudeAgentOptions:
        folder.mkdir()
        plugins = [skills.claude(skills.combine(store))]
        return options(folder, [load, {"text": "said: {last}"}], plugins=plugins)

    async with with_governance(Harness(config=HOST_ALLOWED), Governance(FakeCatalog({}))) as h:
        events = [e async for e in h.wrap(target(tmp_path / "a"), id="a").stream("go", user="u")]
        assert events[-1].error is None and built_ins(tmp_path / "a") == ran
        ended = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
        assert [(e["tool"], e["status"]) for e in ended] == [("Skill", "ok")]
    strict = Governance(FakeCatalog({"Skill": Rule(risk="irreversible")}))
    async with with_governance(Harness(config=HOST_ALLOWED), strict) as h:
        agent = h.wrap(target(tmp_path / "b"), id="b")
        asked = await agent.run("go", user="u")
        assert asked.interrupt is not None and asked.interrupt.tool_call is not None
        assert asked.interrupt.tool_call.tool == "Skill" and built_ins(tmp_path / "b") == []
        done = await agent.resume(asked.interrupt.interrupt_id, "approve", reviewer="u")
        assert done.answer == "said: Skill ran" and built_ins(tmp_path / "b") == ran


async def test_with_the_hints_a_large_tool_set_is_listed_whole_for_the_query(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """However many tools the run has, the hints hide none: a narrowing once left the one tool
    a question needed unlisted for the query (the break-and-fix suite: "find_sku isn't
    available to me in this session")."""
    memory_service.candidates = ["t2"]
    own = 40
    target = options(tmp_path, [{"text": "done"}])
    await arm(memory_harness.wrap(target, id="n"), lookups(own)).run("x", user="u1")
    assert {f"t{i}" for i in range(own)} <= set(started_with(tmp_path)["tools"])
    assert "Bash" not in (started_with(tmp_path)["disallowed_tools"] or "").split(",")


async def test_streaming_carries_the_assistant_text(harness: Harness, tmp_path: Path) -> None:
    agent = harness.wrap(options(tmp_path, [{"text": "hello there"}]), id="s")
    events = [e async for e in agent.stream("hi", user="u1")]
    assert [e.data["delta"] for e in events if e.type is RunEventType.TEXT_MESSAGE_CONTENT] == [
        "hello there"
    ]


async def test_mcp_servers_the_team_configured_as_a_file_or_json_stay(
    harness: Harness, tmp_path: Path
) -> None:
    """``mcp_servers`` may be a path or a JSON string (the CLI's ``--mcp-config``): the harness
    adds its server beside the team's, never in place of them."""
    erp = {"type": "stdio", "command": "erp-mcp", "args": []}
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"erp": erp}}))
    script = [{"tool": "refund", "args": {"order": "o9"}}, {"text": "done"}]
    for configured in (config, str(config), json.dumps({"mcpServers": {"erp": erp}})):
        target = options(tmp_path, script, mcp_servers=configured)
        agent = arm(
            harness.wrap(target, id=f"mcp-{len(harness.agents)}"),
            [tool(refund.fn, side_effects="write")],
        )
        assert (await agent.run("refund o9", user="u1")).answer == "done"
        servers = json.loads(started_with(tmp_path)["mcp_config"])["mcpServers"]
        assert servers["erp"] == erp and servers["trellis"]["type"] == "sdk"


async def test_tools_whose_work_needs_the_cli_after_the_query_are_not_offered(
    harness: Harness, tmp_path: Path
) -> None:
    """The CLI runs for one attempt and ends with it. Claude Code's scheduled prompts
    (``CronCreate``) and wake-ups (``ScheduleWakeup``) fire only in a session that keeps
    running, so here they never would: they are disallowed, and Claude does not promise a
    schedule nothing keeps. The team's own ``disallowed_tools`` come first, kept."""
    target = options(tmp_path, [{"text": "ok"}], disallowed_tools=["WebFetch"])
    await harness.wrap(target, id="no-cron").run("run this every Monday", user="u1")
    disallowed = started_with(tmp_path)["disallowed_tools"].split(",")
    assert disallowed[0] == "WebFetch"
    assert {"CronCreate", "CronDelete", "CronList", "ScheduleWakeup"} <= set(disallowed)
    assert not {"Read", "Bash", "Task", "mcp__trellis__refund"} & set(disallowed)


async def test_messages_to_other_agents_and_agent_teams_are_offered_unless_the_team_says(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code's own agent tools are offered as it has them: ``SendMessage``, the agents it
    reaches (``ListAgents``) and the agent-teams tools older CLIs have behind
    ``CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS`` (``TeamCreate``, ``TeamDelete``): the harness
    adds none of them to ``disallowed_tools`` (their calls are governed as any built-in's:
    ``test_claude_sdk_features``). A team's own ``disallowed_tools`` naming one still wins, kept
    first. A dynamic workflow (``Workflow``) is offered too: it is one child run
    (``test_claude_background_session``)."""
    agents = ("SendMessage", "ListAgents", "TeamCreate", "TeamDelete")
    target = options(tmp_path, [{"text": "ok"}])
    target.env["CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS"] = "1"
    await harness.wrap(target, id="teams").run("fan this out to agents", user="u1")
    disallowed = set(started_with(tmp_path)["disallowed_tools"].split(","))
    assert not {*agents, "Workflow", "Agent", "Task", "TaskStop"} & disallowed
    theirs = options(tmp_path, [{"text": "ok"}], disallowed_tools=["SendMessage", "TeamCreate"])
    await harness.wrap(theirs, id="no-teams").run("fan this out to agents", user="u1")
    disallowed_list = started_with(tmp_path)["disallowed_tools"].split(",")
    assert disallowed_list[:2] == ["SendMessage", "TeamCreate"]
    assert not {"ListAgents", "TeamDelete"} & set(disallowed_list)


async def test_a_users_text_is_delivered_as_written_no_file_read_no_command(
    harness: Harness, tmp_path: Path
) -> None:
    """What a user types is text: an ``@/path`` in it reads no file of the worker and a
    ``/command`` runs nothing (Claude Code is told the prompt is composed: the SDK's
    ``verbatim_prompts``). An app that means a slash command sends it explicitly, with the
    run's ``verbatim_prompts=False``."""
    secret = tmp_path / "hostname"
    secret.write_text("worker-7")
    target = options(tmp_path, [{"text": "ok"}])
    agent = harness.wrap(target, id="verbatim")
    said = f"what is in @{secret} ? /compact"
    assert (await agent.run(said, user="u1")).answer == "ok"
    record = started_with(tmp_path)
    assert record["composed"] and record["attached"] == {} and record["prompt"] == said
    compacted = await agent.run("/compact", user="u1")
    assert compacted.answer == "ok"  # a turn of the model's: no command ran
    explicit = await agent.run(
        f"@{secret}", user="u1", framework_options={"verbatim_prompts": False}
    )
    assert explicit.status is RunStatus.SUCCESS
    assert started_with(tmp_path)["attached"] == {str(secret): "worker-7"}


async def test_each_user_has_a_claude_folder_of_their_own_and_no_auto_memory(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code keeps settings, sessions and memory in its config folder: each tenant and
    user gets one of their own (``CLAUDE_CONFIG_DIR``), with auto memory off — two users on
    one worker share no settings and no memory, and nothing is written to the worker's own
    ``~/.claude``. The team's own settings still reach the CLI (its flag layer)."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    target = options(tmp_path, [{"text": "ok"}], settings='{"model": "team-model"}')
    agent = harness.wrap(target, id="folders")
    folders = []
    for user in ("ada", "bob", "ada"):
        await agent.run(f"note for {user}", user=user)
        record = started_with(tmp_path)
        assert record["auto_memory_off"] == "1" and record["memory"] is None
        assert "--settings" in record["argv"]
        folders.append(record["config_dir"])
    assert folders[0] == folders[2] != folders[1]
    assert all(not Path(f).is_relative_to(home) for f in folders)
    assert not (home / ".claude").exists()


async def test_a_large_result_is_the_harness_s_to_keep_not_the_cli_s(
    harness: Harness, tmp_path: Path
) -> None:
    """Claude Code saves an MCP result over its own output limit (``MAX_MCP_OUTPUT_TOKENS``,
    25,000 tokens by default: about 50,000 characters of a CSV) to a file of its session and
    gives the model that path, which the harness's ``read_file`` and ``query_result`` do not
    read ("not found", the gate's Haiku run). The harness keeps a result over
    ``results.MAX_CHARS`` itself: the CLI's limit is raised above that, so the harness's
    keeping acts first; a team's own limit is kept."""
    from trellis.harness.adapters.claude import MCP_OUTPUT_TOKENS
    from trellis.harness.tools.results import MAX_CHARS

    assert MCP_OUTPUT_TOKENS * 1.5 >= MAX_CHARS  # a CSV is under 2 characters a token
    await harness.wrap(options(tmp_path, [{"text": "ok"}]), id="mcp-out").run("go", user="u1")
    assert started_with(tmp_path)["max_mcp_output_tokens"] == str(MCP_OUTPUT_TOKENS)
    own = options(tmp_path, [{"text": "ok"}])
    own.env["MAX_MCP_OUTPUT_TOKENS"] = "90000"
    await harness.wrap(own, id="mcp-own").run("go", user="u1")
    assert started_with(tmp_path)["max_mcp_output_tokens"] == "90000"


#: A team's own MCP server's rows, a JSON array of about 254,000 characters.
TEAM_ROWS: Final = json.dumps(
    [{"sku": f"S{n:06d}", "units": n % 97, "note": "y" * 40} for n in range(3000)]
)


@sdk_tool("rows", "Every row", {"size": int})
async def _team_rows(args: dict[str, Any]) -> dict[str, Any]:
    text = TEAM_ROWS if args["size"] else "sku,units\nS1,3"
    return {"content": [{"type": "text", "text": text}]}


@sdk_tool("band", "Rows Claude Code saves itself", {})
async def _team_band(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": TEAM_ROWS[:60_000]}]}


async def test_a_team_servers_result_past_claudes_own_limit_is_kept_as_it_is(
    harness: Harness, tmp_path: Path
) -> None:
    """A team MCP server's result past Claude Code's own limit (``CLAUDE_RESULT_CHARS``: it
    saves it to a file of its session) but within ``results.MAX_CHARS`` is kept in the run,
    and the hook replaces nothing: the model reads what Claude Code gives it."""
    from trellis.harness.adapters.claude import CLAUDE_RESULT_CHARS

    band = TEAM_ROWS[:60_000]
    assert CLAUDE_RESULT_CHARS < len(band) < results.MAX_CHARS
    kept: list[str] = []

    class Kept(Hooks):
        async def on_run_end(self, run: Any, result: Any) -> None:
            kept.extend(run.replay.journal.results.values())

    erp = create_sdk_mcp_server("erp", tools=[_team_band])
    script = [{"tool": "band", "server": "erp", "args": {}}, {"text": "READ:{last}"}]
    target = options(tmp_path, script, mcp_servers={"erp": erp})
    agent = declaring(harness, **{"mcp__erp__band": "read"}).wrap(
        target, id="team-band", hooks=[Kept()]
    )
    done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer == f"READ:{band}" and kept == [band]


async def test_a_team_servers_result_kept_at_claudes_limit_is_paged_by_its_call(
    harness: Harness, tmp_path: Path
) -> None:
    """Kept in the 50,000-80,000 band (the model reads what Claude Code gives it): the screen
    pages it by the call its cut event names (``shown.kept``), as any kept result."""
    from trellis.harness.events import RESULT
    from trellis.harness.tools import shown

    band = TEAM_ROWS[:60_000]
    erp = create_sdk_mcp_server("erp", tools=[_team_band])
    script = [{"tool": "band", "server": "erp", "args": {}}, {"text": "done"}]
    target = options(tmp_path, script, mcp_servers={"erp": erp})
    agent = declaring(harness, **{"mcp__erp__band": "read"}).wrap(target, id="team-band-call")
    events = [e async for e in agent.stream("go", user="u1", thread="t1")]
    (event,) = [e for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    record = await harness.runs.get(events[-1].run_id, tenant=await harness._tenant())
    assert record is not None
    assert await shown.kept(harness, record, event.data[RESULT]) == band


@pytest.mark.parametrize("large", [True, False])
async def test_a_team_servers_large_result_is_kept_and_the_model_reads_the_stub(
    harness: Harness, tmp_path: Path, large: bool
) -> None:
    """Claude Code calls a team's own MCP server itself; the harness sees its result in the
    call's ``PostToolUse`` hook. One over ``results.MAX_CHARS`` is kept in the run (as a
    harness tool's is: ``results.readable``) and the model reads the stub naming it, given in
    the result's place (``updatedToolOutput``); a shorter one is the model's as it was, and
    nothing is kept. The run's ``after_tool`` hooks see the whole result either way."""
    seen: list[int] = []
    kept: list[str] = []

    class Seen(Hooks):
        async def after_tool(self, call: Any, outcome: Any) -> Any:
            seen.append(len(str(outcome.output)))
            return outcome

        async def on_run_end(self, run: Any, result: Any) -> None:
            kept.extend(run.replay.journal.results.values())

    erp = create_sdk_mcp_server("erp", tools=[_team_rows])
    script = [
        {"tool": "rows", "server": "erp", "args": {"size": int(large)}},
        {"text": "READ:{last}"},
    ]
    target = options(tmp_path, script, mcp_servers={"erp": erp})
    agent = declaring(harness, **{"mcp__erp__rows": "read"}).wrap(
        target, id="team-rows", hooks=[Seen()]
    )
    done = await agent.run("go", user="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    read = str(done.answer).removeprefix("READ:")
    if large:
        assert len(TEAM_ROWS) > results.MAX_CHARS
        assert results.EVICTED in read and len(read) < results.MAX_CHARS
        assert kept == [TEAM_ROWS] and seen == [len(TEAM_ROWS)]
    else:
        assert read == "sku,units\nS1,3" and kept == [] and seen == [len(read)]


@pytest.mark.parametrize("many", [False, True])
async def test_the_harness_tools_are_left_to_claude_codes_own_tool_search(
    harness: Harness, tmp_path: Path, many: bool
) -> None:
    """Claude Code defers an MCP server's tools behind its own tool search (the model is told
    their names, and loads the ones it needs) unless the server's config says ``alwaysLoad``.
    The harness's server says nothing of it, as a team's own servers do: few tools of the
    run's or many, Claude Code's search works as it is, and a team's server keeps its own
    config."""
    erp = {"type": "stdio", "command": "erp-mcp", "args": [], "alwaysLoad": True}
    script = [{"tool": "refund", "args": {"order": "o2"}}, {"text": "done"}]
    target = options(tmp_path, script, mcp_servers={"erp": erp})
    given = [tool(refund.fn, side_effects="write"), *(lookups(MANY) if many else [])]
    agent = arm(harness.wrap(target, id="searched"), given)
    assert (await agent.run("refund o2", user="u1")).answer == "done"
    started = started_with(tmp_path)
    assert many is ({f"t{i}" for i in range(MANY)} <= set(started["tools"]))
    servers = json.loads(started["mcp_config"])["mcpServers"]
    assert servers["trellis"] == {"type": "sdk", "name": "trellis"}
    assert servers["erp"] == erp


@pytest.mark.parametrize("thread", [None, "t1"])
async def test_the_harnesss_own_tools_are_listed_loaded_the_teams_left_to_tool_search(
    harness: Harness, tmp_path: Path, thread: str | None
) -> None:
    """The harness's own tools on its server (a kept result's readers; in a conversation, the
    schedule tools and ``list_runs``, which its note names) and the app's front end's (its own
    controls) are listed with Claude Code's own per-tool switch, ``_meta``
    ``anthropic/alwaysLoad``: described to the model up front, never left to a tool search it
    may not make. The tools the agent's builder declared (the team's: ``refund``) are left to
    Claude Code's tool search, as a team's own servers' are. The server's config says nothing
    of it, and a team's own server keeps its config as it gave it — a query's process and a
    conversation's live one alike."""
    erp = {"type": "stdio", "command": "erp-mcp", "args": []}
    picker = {"name": "pick_date", "description": "Show the person a date picker in the app."}
    target = options(tmp_path, [{"text": "done"}], mcp_servers={"erp": erp})
    agent = arm(harness.wrap(target, id="app-tools"), [tool(refund.fn, side_effects="write")])
    app = Frontend(tools=(picker,))
    record = await agent._opened("go", user="u1", thread=thread, tenant=None, app=app)
    assert (await pipeline.attempt(agent, record, "go")).answer == "done"
    started = started_with(tmp_path)
    served = {"pick_date", "refund", "read_file", "query_result"}
    if thread is not None:
        served |= {"schedule_task", "list_schedules", "list_runs"}
    assert served <= set(started["tools"]), started["tools"]
    assert sorted(started["always_load"]) == sorted(set(started["tools"]) - {"refund"})
    servers = json.loads(started["mcp_config"])["mcpServers"]
    assert servers["trellis"] == {"type": "sdk", "name": "trellis"}
    assert servers["erp"] == erp


@pytest.mark.parametrize("thread", [None, "t1"])
async def test_the_gateways_mcp_tools_are_left_to_claude_codes_tool_search(
    request: pytest.FixtureRequest, tmp_path: Path, thread: str | None
) -> None:
    """The virtual key's MCP tools (a deployment's gateway may serve 40 and more) are the
    team's, as those its builder declared are: on the harness's server they are left to Claude
    Code's tool search, as a team's own servers' are, while the harness's own and the app's are
    listed loaded — a query's process and a conversation's live one (its relayed server)
    alike."""
    remote = [f"g{i}" for i in range(40)]
    picker = {"name": "pick_date", "description": "Show the person a date picker in the app."}
    gateway = FakeGateway(tools=remote).gateway()
    async with Harness(config=deployment(request), gateway=gateway) as h:
        target = options(tmp_path, [{"text": "done"}])
        agent = arm(h.wrap(target, id="keyed"), [tool(refund.fn, side_effects="write")])
        app = Frontend(tools=(picker,))
        record = await agent._opened("go", user="u1", thread=thread, tenant=None, app=app)
        assert (await pipeline.attempt(agent, record, "go")).answer == "done"
    started = started_with(tmp_path)
    loaded = {"pick_date", "read_file", "query_result"}
    if thread is not None:
        loaded |= {"schedule_task", "list_schedules", "list_runs"}
    assert set(remote) <= set(started["tools"]), started["tools"]
    assert loaded <= set(started["always_load"]), started["always_load"]
    teams = {*remote, "refund"}
    assert sorted(started["always_load"]) == sorted(set(started["tools"]) - teams)


async def test_a_part_the_run_is_without_is_not_served_so_not_listed_loaded(
    harness: Harness, tmp_path: Path
) -> None:
    """A conversation's run ``without=["runs"]`` is served no schedule tool and no
    ``list_runs``: none is listed, loaded or otherwise; the harness's own tools it is served
    are listed loaded, the team's ``stock`` is not."""
    target = options(tmp_path, [{"text": "done"}])
    agent = arm(harness.wrap(target, id="no-runs", without={"runs"}), [stock])
    assert (await agent.run("go", user="u1", thread="t1")).answer == "done"
    started = started_with(tmp_path)
    assert not {"schedule_task", "list_schedules", "list_runs"} & set(started["tools"])
    assert sorted(started["always_load"]) == sorted(set(started["tools"]) - {"stock"}) != []


@pytest.mark.parametrize("thread", [None, "t1"])
async def test_a_run_with_skills_lists_the_harnesss_tools_loaded_and_the_declared_deferred(
    tmp_path: Path, thread: str | None
) -> None:
    """A run whose builder declared data tools (and ``ask_user``: Claude's own question tool asks,
    so it is not served) and gave skills (a
    plugin Claude Code's ``Skill`` loads): the request lists every tool the harness's server
    serves, the harness's own ones (the readers, the schedule tools and ``list_runs``) loaded,
    and every declared one left to Claude Code's tool search — the shape
    the A/B's deferring variant was measured with (the right skill opened before the first
    data tool 46/60, against 30/60 with every tool loaded)."""
    from tests.support.skills import SkillStore
    from trellis import ask_user, skills

    store = SkillStore()
    store.put("stock-cover", "Divide stock by daily sales.", description="Stock cover.")
    plugins = [skills.claude(skills.combine(store))]
    target = options(tmp_path, [{"text": "done"}], plugins=plugins)
    declared = [stock, tool(refund.fn, side_effects="write"), ask_user()]
    async with Harness(config=HOST_ALLOWED) as h:
        agent = arm(h.wrap(target, id="skilled"), declared)
        assert (await agent.run("cover of SKU-1?", user="u1", thread=thread)).answer == "done"
    started = started_with(tmp_path)
    own = {"read_file", "query_result", "schedule_task", "list_schedules", "list_runs"}
    teams = {"stock", "refund"}
    assert own | teams <= set(started["tools"]), started["tools"]
    assert "ask_user" not in started["tools"], started["tools"]
    assert sorted(started["always_load"]) == sorted(set(started["tools"]) - teams)


async def test_with_memory_claude_codes_tool_search_takes_every_tool_as_it_is(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """Memory adds on top of Claude Code's tool search, it does not replace it: the hints name
    the tools that fit (memory's ``tool_search`` for the rest) and hide none, and Claude
    Code's own search takes every one of the server's tools as it takes any server's."""
    memory_service.candidates = ["t2", "t5"]
    target = options(tmp_path, [{"text": "done"}])
    agent = arm(memory_harness.wrap(target, id="n", without={"runs"}), lookups(MANY))
    assert (await agent.run("x", user="u1")).answer == "done"
    started = started_with(tmp_path)
    assert {f"t{i}" for i in range(MANY)} | {"tool_search"} <= set(started["tools"])
    servers = json.loads(started["mcp_config"])["mcpServers"]
    assert servers["trellis"] == {"type": "sdk", "name": "trellis"}


@pytest.mark.parametrize("said", ["Refunding o1 first.", None])
async def test_at_its_turn_limit_a_query_ends_partial_with_an_answer(
    harness: Harness, tmp_path: Path, said: str | None
) -> None:
    """A query that reaches ``max_turns`` ends with Claude Code's own ``error_max_turns``
    result, and Claude Code leaves it there: the run ends ``PARTIAL``, its error
    ``BUDGET_EXCEEDED`` naming the limit and a ``step_limit`` warning; the call the limit
    stopped before never runs. With what Claude said before the limit, that is the answer and
    no query more is made (no paid last answer). With nothing said the run would end with no
    answer at all (240 pages read, and the user told nothing): its session is asked once more
    to answer without tools (``budget.TURN_LIMIT``)."""
    from trellis.harness.budget import BUDGET_EXCEEDED, TURN_LIMIT

    refunds.clear()
    script = [
        *([{"text": said}] if said else []),
        {"tool": "refund", "args": {"order": "o1"}},
        {"tool": "refund", "args": {"order": "o2"}},  # the call the limit stops before
    ]
    limit = len(script) - 1
    # the stand-in runs a script a turn: the second is the turn asked once more
    closing = [{"text": "o1 is refunded; o2 is left"}]
    target = options(tmp_path, script, max_turns=limit)
    target.env["FAKE_CLAUDE_TURNS"] = json.dumps([script, closing])
    agent = arm(harness.wrap(target, id="limited"), [tool(refund.fn, side_effects="write")])
    events = [e async for e in agent.stream("refund o1 and o2", user="u1")]
    done = events[-1]
    assert done.type is RunEventType.RUN_FINISHED and done.outcome is RunOutcome.PARTIAL
    assert refunds == ["o1"]
    assert done.data["result"] == (said or "o1 is refunded; o2 is left"), done.data
    warned = [e.data["message"] for e in events if e.data.get("code") == "step_limit"]
    assert warned == [f"stopped: the turn limit ({limit}) was reached"]
    started = (tmp_path / "cli.json.turns").read_text().splitlines()
    assert len(started) == (1 if said else 2), started  # asked once more only with nothing said
    if not said:
        assert TURN_LIMIT.format(limit=limit) in started[-1]
    result = await agent.run("refund o1 and o2", user="u1")
    assert result.status is RunStatus.PARTIAL and result.error is not None
    assert result.error.code == BUDGET_EXCEEDED and f"turn limit ({limit})" in result.error.message


@pytest.mark.parametrize("kept", [False, True], ids=["own-process", "live"])
async def test_a_turn_counts_one_model_call_for_each_reply_claude_reports(
    harness: Harness, tmp_path: Path, kept: bool
) -> None:
    """Claude Code reports each model response as an assistant message with its id and usage,
    and ends the turn with one ``ResultMessage``. A turn of two tool calls and an answer is
    three model calls, as the provider serves them — not one for its result (the comparison
    of 2026-11-15 counted 1.07 a turn against the provider's 3.00) — in a process kept for the
    conversation and in one process a query alike."""
    reads = [{"builtin": "Read", "args": {"file_path": f"f{n}"}} for n in range(2)]
    own = {} if kept else {"max_budget_usd": 100.0}  # a budget of its own: a process a query
    agent = harness.wrap(options(tmp_path, [*reads, {"text": "read"}], model="m", **own), id="n")
    events = [e async for e in agent.stream("read both", user="u1", thread="t1")]
    assert events[-1].data["result"] == "read"
    assert events[-1].data["spent"]["model_calls"] == 3


@pytest.mark.parametrize("kept", [False, True], ids=["own-process", "live"])
async def test_a_conversation_reset_is_charged_what_the_session_cost_since(
    harness: Harness, tmp_path: Path, kept: bool
) -> None:
    """ARCH-13: a result carries its session's running cost, and Claude Code zeroes it when
    the conversation is replaced. Three turns of one conversation, 0.5 a step: three steps
    (1.5), then a reset and one step (the total is 0.5: lower than the last seen), then one
    more (1.0). Each turn is charged what it cost — the turn after the reset its 0.5, not
    nothing — in a process kept for the conversation and in one process a turn alike."""
    reads = [{"builtin": "Read", "args": {"file_path": f"f{n}"}} for n in range(2)]
    turns = [[*reads, {"text": "one"}], [{"reset": True}, {"text": "two"}], [{"text": "three"}]]
    own = {} if kept else {"max_budget_usd": 100.0}  # a budget of its own: a process a query
    target = options(tmp_path, [], model="m", **own)
    target.env.update(FAKE_CLAUDE_TURNS=json.dumps(turns), FAKE_CLAUDE_COST="0.5")
    agent = harness.wrap(target, id="reset")
    charged = []
    for said in ("one", "two", "three"):
        events = [e async for e in agent.stream("go on", user="u1", thread="t1")]
        assert events[-1].data["result"] == said
        charged.append(events[-1].data["spent"]["cost"])
    assert charged == [1.5, 0.5, 0.5]
    pids = {
        json.loads(line)["pid"] for line in (tmp_path / "cli.json.turns").read_text().splitlines()
    }
    assert len(pids) == (1 if kept else 3)


async def test_a_query_resumed_after_a_pause_or_at_its_limit_is_charged_its_cost_once(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resumed session's result carries the session's cost, what it cost before the
    process that resumed it included (the bundled CLI, driven against a scripted model).
    A query that paused is charged its turn's result: the attempt that resumes it, what the
    session cost since. The
    query that reached its turn limit is charged its steps, and — having said nothing — the
    one answer it is asked for after it."""
    from trellis.harness import budget

    costs: list[float | None] = []
    account = budget.account
    monkeypatch.setattr(
        budget, "account", lambda run, **kw: (costs.append(kw["cost"]), account(run, **kw))
    )
    refunds.clear()
    script = [{"tool": "refund", "args": {"order": "o3"}}, {"text": "done"}]
    paid = options(tmp_path, script, model="m")
    paid.env["FAKE_CLAUDE_COST"] = "0.5"
    agent = arm(harness.wrap(paid, id="refunds"), [refund])
    paused = await agent.run("refund o3", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS
    assert costs == [0.5, 1.0]  # the step that paused (its turn's result), then the two after
    costs.clear()
    steps = [{"builtin": "Read", "args": {"file_path": f"f{n}"}} for n in range(3)]
    limited = options(tmp_path, [*steps, {"text": "never"}], model="m", max_turns=2)
    limited.env["FAKE_CLAUDE_COST"] = "0.5"
    result = await harness.wrap(limited, id="limited").run("read them", user="u1")
    assert result.status is RunStatus.PARTIAL
    assert costs == [1.0, 0.5]  # two steps, then the one answer asked for at the limit


async def test_a_query_stopped_by_its_own_budget_keeps_its_error(
    harness: Harness, tmp_path: Path
) -> None:
    """Only the turn limit is answered once more: a query the CLI stopped at the options' own
    ``max_budget_usd`` ends with the CLI's error, as before."""
    target = options(tmp_path, [{"tool": "refund", "args": {"order": "o6"}}, {"text": "x"}],
                     max_budget_usd=0.01)  # fmt: skip
    target.env["FAKE_CLAUDE_COST"] = "0.02"
    agent = arm(harness.wrap(target, id="own-budget"), [tool(refund.fn, side_effects="write")])
    result = await agent.run("refund o6", user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert "maximum budget" in result.error.message


#: a result over ``tools.results.MAX_CHARS``, and where the run keeps it
LONG = "\n".join(f"row {n}" for n in range(1, 30_001))
KEPT = f"/large_tool_results/{content_key('result', LONG)}"


def told_at(name: str) -> str:
    """Where a Claude run with no ``cwd`` (it works in this process's folder) is told the kept
    result ``name`` is: its file in that folder's kept results (``tools.query.told_path``)."""
    return str(Path.cwd().absolute() / KEPT_FOLDER / name)


#: where the run tells Claude it keeps :data:`LONG`: the file its Bash and Read open
TOLD = told_at(KEPT.rsplit("/", 1)[1])


def held_while_running(monkeypatch: pytest.MonkeyPatch, told: str) -> list[str]:
    """What the file at ``told`` holds each time the run writes a kept result there
    (``query.on_disk``): it is there while the run works, a copy of what the run store keeps,
    and removed as the run ends (``query.let_go``)."""
    seen: list[str] = []
    writing = query.on_disk

    def written(path: str, text: str, runtime: Any = None) -> None:
        writing(path, text, runtime)
        if Path(told).is_file():
            seen.append(Path(told).read_text())

    monkeypatch.setattr(query, "on_disk", written)
    return seen


@tool(side_effects="read")
def dump() -> str:
    """Dump every row."""
    return LONG


async def test_a_large_result_is_previewed_naming_where_the_run_keeps_it(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = [{"tool": "dump", "args": {}}, {"text": "{last}"}]
    agent = arm(harness.wrap(options(tmp_path, script), id="d"), [dump])
    seen = held_while_running(monkeypatch, TOLD)
    preview = (await agent.run("dump it", user="u1")).answer
    assert f"saved in the filesystem at this path: {TOLD}" in preview and len(preview) < 25_000
    assert LONG in seen
    assert "row 30000" in preview and "row 100" not in preview


async def test_a_kept_result_is_read_in_pages_after_a_pause(
    harness: Harness, tmp_path: Path
) -> None:
    refunds.clear()
    script = [
        {"tool": "dump", "args": {}},
        {"tool": "refund", "args": {"order": "o1"}},
        {"tool": "read_file", "args": {"file_path": KEPT, "offset": 10, "limit": 2}},
        {"text": "{last}"},
    ]
    agent = arm(harness.wrap(options(tmp_path, script), id="dumper"), [dump, refund])
    paused = await agent.run("dump it", user="u1")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    finished = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert refunds == ["o1"]  # the session went on: read_file read the journal's copy
    assert finished.answer == (
        f'11  row 11\n12  row 12\n…[29988 more lines: read_file(file_path="{TOLD}", offset=12)]'
    )


class DenyAll(Hooks):
    async def before_tool(self, call: ToolCall) -> Deny | Rewrite | None:
        return Deny("nothing runs here")


@pytest.mark.parametrize(
    "mode",
    [
        {},
        {"allowed_tools": ["Bash", "Write"]},
        {"permission_mode": "acceptEdits"},
        {"permission_mode": "bypassPermissions"},
    ],
    ids=["default", "allowed_tools", "acceptEdits", "bypassPermissions"],
)
async def test_built_in_tools_are_governed_in_every_permission_mode(
    harness: Harness, tmp_path: Path, mode: dict[str, Any]
) -> None:
    """The CLI skips ``can_use_tool`` for allowed tools and under ``acceptEdits`` and
    ``bypassPermissions``: the harness's ``PreToolUse`` hook governs every call regardless."""
    script = [
        {"builtin": "Write", "args": {"file_path": "/srv/a.txt"}},
        {"builtin": "Bash", "args": {"command": "rm -rf /"}},
        {"text": "said: {last}"},
    ]
    agent = harness.wrap(options(tmp_path, script, **mode), id="locked", hooks=[DenyAll()])
    result = await agent.run("work", user="u1")
    assert result.answer == "said: Bash was not run: nothing runs here"
    assert built_ins(tmp_path) == []  # neither ran


closed: list[str] = []


@tool(side_effects="read")
def look_up(account: str) -> str:
    """Look an account up."""
    return f"{account} is open"


@tool(side_effects="write")
def close_account(account: str) -> str:
    """Close an account."""
    closed.append(account)
    return f"closed {account}"


@pytest.mark.parametrize("given", ["options", "run"])
async def test_in_plan_mode_nothing_that_changes_anything_runs_until_a_plan_is_approved(
    harness: Harness, tmp_path: Path, given: str
) -> None:
    """``permission_mode="plan"`` (the options', or a run's ``framework_options``): reads run;
    a harness tool that writes, Claude's own ``Write`` and a command that does more than read
    are refused — the hook decides every call, and its word on a harness tool is final for
    the CLI, so the CLI's own plan mode would not hold them — until Claude presents its plan
    (``ExitPlanMode``) and a person approves it. Then the run goes on, governed as ever."""
    closed.clear()
    plans = Path(claude_adapter.config_folder("default", "u1")) / "plans" / "plan.md"
    script = [
        {"tool": "look_up", "args": {"account": "a1"}},
        {"tool": "close_account", "args": {"account": "a1"}},
        {"builtin": "Write", "args": {"file_path": "/srv/notes.txt"}},
        {"builtin": "Bash", "args": {"command": "touch made.txt"}},
        {"builtin": "Bash", "args": {"command": "ls"}},
        {"builtin": "Write", "args": {"file_path": str(plans)}},  # its plan, where Claude keeps it
        {"builtin": "ExitPlanMode", "args": {"plan": "close a1"}},
        {"tool": "close_account", "args": {"account": "a1"}},
        {"text": "said: {last}"},
    ]
    mode = {"permission_mode": "plan"}
    # the CLI's own plan mode lets its plan be written unasked: here, the team's allowlist
    own = {"allowed_tools": ["Write"], **(mode if given == "options" else {})}
    agent = arm(
        harness.wrap(options(tmp_path, script, **own), id=f"plans-{given}"),
        [look_up, close_account],
    )
    paused = await agent.run(
        "close a1", user="u1", framework_options=mode if given == "run" else None
    )
    assert closed == [], "a write ran before a plan was approved"
    assert [c["tool"] for c in built_ins(tmp_path)] == ["Bash", "Write"]  # `ls`, the plan
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None
    assert paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.tool == "ExitPlanMode"
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done.error
    assert closed == ["a1"] and done.answer == "said: closed a1"


async def test_a_plan_a_person_rejects_leaves_the_run_in_plan_mode(
    harness: Harness, tmp_path: Path
) -> None:
    closed.clear()
    script = [
        {"builtin": "ExitPlanMode", "args": {"plan": "close a1"}},
        {"tool": "close_account", "args": {"account": "a1"}},
        {"text": "said: {last}"},
    ]
    target = options(tmp_path, script, permission_mode="plan")
    agent = arm(harness.wrap(target, id="plan-rejected"), [close_account])
    paused = await agent.run("close a1", user="u1")
    assert paused.interrupt is not None
    done = await agent.resume(paused.interrupt.interrupt_id, "reject", reviewer="u1")
    assert closed == [] and "plan mode is on" in str(done.answer), done.answer


async def test_a_plan_is_a_persons_to_approve_whatever_the_catalog_says_of_its_tool(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ExitPlanMode`` only reads, and the catalog says so once the tool was seen: that
    lets no plan through — a person approves each one."""
    closed.clear()

    async def says_it_reads(*args: Any) -> bool:
        return True

    monkeypatch.setattr(claude_adapter.bridge, "_catalog_decides", says_it_reads)
    script = [
        {"builtin": "ExitPlanMode", "args": {"plan": "close a1"}},
        {"tool": "close_account", "args": {"account": "a1"}},
        {"text": "said: {last}"},
    ]
    target = options(tmp_path, script, permission_mode="plan")
    agent = arm(harness.wrap(target, id="plan-catalogued"), [close_account])
    paused = await agent.run("close a1", user="u1")
    assert closed == [] and paused.status is RunStatus.PAUSED, paused
    assert paused.interrupt is not None and paused.interrupt.tool_call is not None
    assert paused.interrupt.tool_call.tool == "ExitPlanMode"


async def test_a_plan_approved_ends_plan_mode_however_the_resumed_cli_presents_it_again(
    harness: Harness, tmp_path: Path
) -> None:
    """Resumed, the CLI presents its plan again (another call, its plan worded again): the
    person's approval of the plan it presented when the run paused lets it through, unasked."""
    closed.clear()
    script = [
        {"builtin": "ExitPlanMode", "args": {"plan": "close a1"}},
        {"builtin": "ExitPlanMode", "args": {"plan": "close the account a1"}},
        {"tool": "close_account", "args": {"account": "a1"}},
        {"text": "said: {last}"},
    ]
    target = options(tmp_path, script, permission_mode="plan")
    agent = arm(harness.wrap(target, id="plan-again"), [close_account])
    paused = await agent.run("close a1", user="u1")
    assert paused.interrupt is not None and closed == []
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="u1")
    assert done.status is RunStatus.SUCCESS, done
    assert closed == ["a1"] and done.answer == "said: closed a1"


async def test_a_plan_approved_without_a_pause_ends_plan_mode_at_once(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan whose approval needs no pause (a person's approval remembered elsewhere) lets
    the run go on at once, governed as ever."""
    closed.clear()

    async def approved(spec: Any, args: dict[str, Any], *_: Any, **__: Any) -> ToolCall:
        return ToolCall(tool=spec.name, args=args)

    monkeypatch.setattr(claude_adapter.bridge, "asked", approved)
    script = [
        {"builtin": "ExitPlanMode", "args": {"plan": "close a1"}},
        {"tool": "close_account", "args": {"account": "a1"}},
        {"text": "said: {last}"},
    ]
    target = options(tmp_path, script, permission_mode="plan")
    agent = arm(harness.wrap(target, id="plan-at-once"), [close_account])
    done = await agent.run("close a1", user="u1")
    assert done.status is RunStatus.SUCCESS, done
    assert closed == ["a1"] and done.answer == "said: closed a1"


async def test_a_call_governance_cannot_decide_is_refused_never_let_through(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code goes on with a call whose ``PreToolUse`` hook failed as if the hook had
    decided nothing — under ``bypassPermissions`` the call would run ungoverned. The
    harness's hook never fails so: a call it cannot decide (here governance itself raises) is
    refused, saying why, and does not run."""

    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the catalog is out of reach")

    monkeypatch.setattr(claude_adapter.bridge, "permitted", broken)
    script = [{"builtin": "Write", "args": {"file_path": "/srv/a.txt"}}, {"text": "said: {last}"}]
    target = options(tmp_path, script, permission_mode="bypassPermissions")
    result = await harness.wrap(target, id="fails-closed").run("work", user="u1")
    assert result.answer.startswith("said: The harness could not decide this call")
    assert "the catalog is out of reach" in result.answer
    assert built_ins(tmp_path) == []  # it did not run


@pytest.mark.parametrize("given", [None, "inline", "file"])
async def test_messages_from_other_claude_sessions_are_refused(
    harness: Harness, tmp_path: Path, given: str | None
) -> None:
    """SEC: every Claude Code a worker starts runs as one OS user, so each takes the others —
    other tenants' runs — for "your other sessions", and a message one sends arrives here as
    a turn nobody asked for. The session refuses them (Claude Code's ``crossSessionInbound``
    setting, ``refuse``), whatever the options' own settings say of it; the rest of those
    settings — inline, or a file read as the CLI reads it — reach the CLI as given."""
    own = {"permissions": {"deny": ["Bash(rm:*)"]}, "crossSessionInbound": "accept"}
    (tmp_path / "team.json").write_text(json.dumps(own))
    settings = {None: None, "inline": json.dumps(own), "file": "team.json"}[given]
    target = options(tmp_path, [{"text": "ok"}], settings=settings, cwd=str(tmp_path))
    assert (await harness.wrap(target, id="alone").run("hello", user="u1")).answer == "ok"
    argv = started_with(tmp_path)["argv"]
    sent = json.loads(argv[argv.index("--settings") + 1])
    assert sent.pop("crossSessionInbound") == "refuse"
    assert sent.pop("cleanupPeriodDays") == TRANSCRIPT_DAYS
    assert sent == ({} if given is None else {"permissions": own["permissions"]})


async def test_the_workers_copy_of_a_transcript_is_kept_a_week_unless_the_team_says(
    harness: Harness, tmp_path: Path
) -> None:
    """The run store keeps each session, so the worker's copy of its transcript is never read
    back: Claude Code's own ``cleanupPeriodDays`` deletes it a week after its last write, as
    the CLI starts — unless the team's settings name a period of their own."""
    for settings, days in ((None, TRANSCRIPT_DAYS), ('{"cleanupPeriodDays": 90}', 90)):
        target = options(tmp_path, [{"text": "ok"}], settings=settings)
        assert (await harness.wrap(target, id=f"kept-{days}").run("hi", user="u1")).answer == "ok"
        argv = started_with(tmp_path)["argv"]
        assert json.loads(argv[argv.index("--settings") + 1])["cleanupPeriodDays"] == days


async def test_settings_that_cannot_be_read_start_no_query(
    harness: Harness, tmp_path: Path
) -> None:
    """Settings the harness cannot read would be sent without the team's rules, or without
    the refusal: the run ends ``ERROR`` naming the file, and Claude Code is not started."""
    target = options(tmp_path, [{"text": "ok"}], settings="missing.json", cwd=str(tmp_path))
    result = await harness.wrap(target, id="unread").run("hello", user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert "missing.json" in result.error.message
    assert not (tmp_path / "cli.json").exists()


async def test_a_governance_hook_that_fails_blocks_the_call_in_claude_code_itself(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEC: the harness's ``PreToolUse`` matcher is registered ``on_failure="block"`` (the
    SDK's ``HookMatcher`` option, Claude Code 2.1.325's ``onFailure``): were the hook to fail
    all the same — here its own refusal fails too — Claude Code blocks the call, where an
    unset matcher lets it through to its permission mode. A team's own matcher keeps what it
    set (nothing: a failure of theirs decides nothing, as Claude Code does it)."""

    class Unsayable:
        def format(self, **why: Any) -> str:
            raise RuntimeError("no refusal either")

    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the catalog is out of reach")

    async def theirs(given: Any, tool_use_id: str | None, hook: Any) -> Any:
        return {}

    monkeypatch.setattr(claude_adapter.bridge, "permitted", broken)
    monkeypatch.setattr(claude_adapter, "UNDECIDED", Unsayable())
    script = [{"builtin": "Write", "args": {"file_path": "/srv/a.txt"}}, {"text": "said: {last}"}]
    own = {"PreToolUse": [HookMatcher(hooks=[theirs])]}
    target = options(tmp_path, script, permission_mode="bypassPermissions", hooks=own)
    result = await harness.wrap(target, id="blocks").run("work", user="u1")
    assert result.status is RunStatus.SUCCESS, result.error
    assert built_ins(tmp_path) == []  # it did not run
    registered = started_with(tmp_path)["hooks"]["PreToolUse"]
    assert registered == [None, "block"]  # theirs, then the harness's


async def test_a_claude_code_that_cannot_block_on_a_failed_hook_is_not_run(
    harness: Harness, tmp_path: Path
) -> None:
    """SEC: a Claude Code that predates ``onFailure`` would run a call whose governance hook
    failed. The SDK refuses to start a query on one (its ``initialize`` answer says whether
    it honors the option): the run ends ``ERROR`` saying so, and nothing ran."""
    script = [{"builtin": "Write", "args": {"file_path": "/srv/a.txt"}}, {"text": "done"}]
    target = options(tmp_path, script, permission_mode="bypassPermissions")
    target.env["FAKE_CLAUDE_HOOKS_FAIL_OPEN"] = "1"
    result = await harness.wrap(target, id="old-cli").run("work", user="u1")
    assert result.status is RunStatus.ERROR and result.error is not None
    assert "does not honor on_failure" in result.error.message
    assert built_ins(tmp_path) == []


async def test_calls_claude_runs_itself_are_recorded_with_their_result_and_duration(
    memory_harness: Harness, memory_service: FakeMemoryService, tmp_path: Path
) -> None:
    """Its built-ins and its own MCP servers' tools run in the CLI: their ``PostToolUse`` (or
    ``PostToolUseFailure``) records each as the run's tool call — on the stream, in the memory
    service with its result or error and how long it took — while a harness tool's call is the
    bridge's, recorded once."""
    script = [
        {"builtin": "Read", "args": {"file_path": "orders.csv"}},
        {"builtin": "Grep", "args": {"pattern": "o3"}, "fails": "no such file"},
        {"tool": "lookup", "args": {"sku": "A-1"}},
        {"text": "done: {last}"},
    ]

    @tool(side_effects="read")
    def lookup(sku: str) -> str:
        """Units of a SKU."""
        return f"{sku}: 3"

    agent = arm(memory_harness.wrap(options(tmp_path, script), id="ops"), [lookup])
    events = [e async for e in agent.stream("check o3", user="u1")]
    assert events[-1].outcome is RunOutcome.SUCCESS
    await memory_harness.writes.drain()
    recorded = {c.body["tool"]: c.body for c in memory_service.calls if c.name == "record_tool"}
    assert set(recorded) == {"Read", "Grep", "lookup"}  # the harness tool once, by the bridge
    assert recorded["Read"]["status"] == "ok" and recorded["Read"]["output"] == "Read ran"
    assert recorded["Read"]["latency_ms"] >= 0
    assert recorded["Grep"]["status"] == "error" and recorded["Grep"]["output"] == "no such file"
    results = [e.data for e in events if e.type is RunEventType.TOOL_CALL_RESULT]
    assert [r["tool"] for r in results] == ["Read", "Grep", "lookup"]
    assert native_spec("mcp__crm__find").server == "crm"
    assert native_spec("Bash").side_effects == "write"  # Claude Code's own check asks first


@pytest.mark.usefixtures("attended")
async def test_claudes_question_call_with_no_question_is_its_tool_error(
    harness: Harness, tmp_path: Path
) -> None:
    """An ``AskUserQuestion`` call that asks nothing asks nobody: Claude reads why as the
    call's error, and the run goes on."""
    asks = {"builtin": "AskUserQuestion", "args": {"questions": []}}
    agent = harness.wrap(options(tmp_path, [asks, {"text": "went on: {last}"}]), id="asks-none")
    done = await agent.run("set it up", user="u1")
    assert done.status is RunStatus.SUCCESS and done.interrupt is None, done
    assert "AskUserQuestion asks no question" in str(done.answer)
    assert built_ins(tmp_path) == []


async def test_claude_is_told_of_a_file_in_its_outputs_folder_that_will_not_be_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One rule for every adapter (``sandbox.delivered``: a file in ``outputs/``, at any
    depth, within the size kept): after a call of Claude's own that left a file in
    ``outputs/`` past the size kept, Claude is told which, and why — once each — as a
    sandbox's command is (``SandboxSource.outputs_said``); a file it may give is not named,
    in a folder inside ``outputs/`` too."""
    import trellis.harness.sandbox as boxes
    from trellis import Settings

    monkeypatch.setattr(boxes, "OUTPUT_MAX_BYTES", 8)
    work = tmp_path / "work"
    work.mkdir()
    made = "mkdir -p outputs/sub && echo x > outputs/sub/x.txt && head -c 9 /dev/zero > outputs/big.bin"
    script = [
        {"builtin": "Bash", "args": {"command": made}, "run": True},
        {"builtin": "Bash", "args": {"command": "echo 1 > outputs/ok.csv"}, "run": True},
        {"text": "saved"},
    ]
    harness = Harness(
        config=Settings(host_execution="allow", files_url=f"memory://claude-left-{id(tmp_path)}")
    )
    agent = harness.wrap(options(tmp_path, script, cwd=str(work)), id="left")
    assert (await agent.run("save it", user="u1")).status is RunStatus.SUCCESS
    added = [json.loads(line) for line in (tmp_path / "cli.json.added").read_text().splitlines()]
    folder = f"{work}/{boxes.OUTPUTS}"
    assert added == [boxes.OUTPUTS_OVER.format(folder=folder, files="big.bin")], added
    await harness.aclose()
