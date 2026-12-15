"""The FEATURES table: every feature the matrix runs, how it is turned on and off, where it does
not apply (and why), where it is not there yet (the audit's gap), and the scenario that checks
it — the behaviour when it is on, and no trace when it is off.

Feature ids are the audit's (``AUDIT_MATRIX.md``, section 1), a letter added where one audit
row is checked by two scenarios (``F30p`` a sub-agent called by the adapter under test, ``F30c``
the adapter under test as the sub-agent). Extension points (features in flight: ``without=``,
hooks, sandbox, HITL v2...) are at the end: each a probe of the API the plan proposes, a strict
xfail until it lands.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import httpx
import respx
from agents import Agent as OpenAIAgent
from agents import function_tool
from agents.sandbox import SandboxAgent
from agents.sandbox.capabilities import Shell
from bifrost_sdk import NO_GATEWAY_TOOLS
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from tests.matrix import way2
from tests.matrix.kit import EMAIL, SECRET, UNKNOWN, Desk
from tests.matrix.model import ADAPTERS, NA, Feature, Gap, Note
from tests.matrix.models import GroupedChat, GroupedChatModel, GroupedModel, Step
from tests.matrix.views import flow
from tests.matrix.world import (
    CONFIRM,
    KEY_TOOL,
    USER,
    Answering,
    NotTimedOut,
    OffButOffered,
    World,
    approve_all,
)
from tests.support.adapters import BUILDERS
from tests.support.arm import arm, native_tools
from tests.support.memory import MEMORY_TOOLS
from tests.support.own_runs import ANSWERED, APPROVAL, DONE, WAITING, WORKING, three
from tests.support.planned import Call, PlannedChat, PlannedChatModel, Reworded
from tests.support.sandbox import PausingSandboxes
from trellis import (
    Harness,
    ReAct,
    Runtime,
    Settings,
    a2a,
    mcp,
    middleware,
    openapi,
    stdio,
    stored,
    tool,
)
from trellis.contracts import (
    InterruptReason,
    Option,
    RunEventType,
    RunStatus,
    ToolCall,
    ToolOutcome,
    ToolSpec,
)
from trellis.harness import agent as agent_notes
from trellis.harness import telemetry
from trellis.harness.a2a import client as a2a_client
from trellis.harness.agent import ABSTAIN_NOTES, ASKING, FITTING, HOW_TO_ASK
from trellis.harness.clients import bifrost
from trellis.harness.credentials import Target
from trellis.harness.events import WARNING
from trellis.harness.governance.catalog import Rule
from trellis.harness.hooks import Ask, Deny, Hooks, Rewrite, Verdict
from trellis.harness.journal import Journal, content_key
from trellis.harness.middleware import RunCheckpointer
from trellis.harness.own_runs import LIST_RUNS
from trellis.harness.prompts import GatewayHeaders
from trellis.harness.sandbox import EXEC, default_files, sandbox
from trellis.harness.schedules import SPECS as SCHEDULE_SPECS
from trellis.harness.schedules import TASK
from trellis.harness.telemetry import DIMENSION_PREFIX as DIMENSION
from trellis.harness.tools import query
from trellis.harness.tools.base import Tool
from trellis.harness.tools.query import KEPT_FOLDER, KEPT_PREFIX
from trellis.harness.tools.results import MAX_LINE

#: How a tool's description says the chain it is in (``tools.links``).
CHAIN: Final = "find_sku → sku_id → get_stock"
#: A real MCP server on the official SDK (stdio; ``tests/support/mcp_server.py``).
MCP_SERVER: Final = Path(__file__).parents[1] / "support" / "mcp_server.py"
#: A real MCP server that asks the person in the middle of a call (MCP elicitation).
MCP_ASKING_SERVER: Final = Path(__file__).parents[1] / "support" / "mcp_asking_server.py"
#: A real MCP server with resources (MCP resources).
MCP_RESOURCES_SERVER: Final = Path(__file__).parents[1] / "support" / "mcp_resources_server.py"

# --------------------------------------------------------------------------- not applicable
NO_MODEL: Final = NA("a function target has no model: your code calls the tools itself")
#: What a LangChain graph is built with natively (ReAct's defaults), when it wants it.
NATIVE_CONTEXT: Final = NA(
    "native: ContextEditingMiddleware and Deep Agents' summarization, which ReAct is built "
    "with (Deep Agents has its summarization by default; add them to create_agent)"
)
OWN_CONTEXT: Final = NA("the framework keeps its own context (its compaction, its trimming)")
ONE_CALL_AT_A_TIME: Final = NA(
    "the scripted Claude CLI calls one tool at a time (the real CLI's concurrency is unverified)"
)
#: Why a Deep Agents graph reads its large result by another path than the scenario's (F26r,
#: F26q): its own read_file keeps files in the graph's state, so its FilesystemMiddleware saves
#: the result itself (/large_tool_results/<call id>) and the run keeps none
#: (``middleware._paged``); its read_file pages that file and query_result queries it by that
#: path (tests/integration/test_large_data.py).
DEEP_AGENTS_KEEP_IT: Final = NA(
    "native: Deep Agents saves a large result itself, under the call's id, and the run keeps "
    "none: its own read_file pages it and query_result queries it by that path, which the "
    "scenario's plan (the run's path) cannot name"
)
NO_TEXT_OUTSIDE_STREAMS: Final = NA("nothing is streamed: no listener in this mode")
FIXED_GRAPH: Final = NA(
    "a graph built with its tools offers those: build it with trellis.middleware() (or use "
    "ReAct) for a run's own tools, a front end's among them"
)


def only_modes(*modes: str, reason: str) -> dict[str, Note]:
    from tests.matrix.model import MODES

    return {m: NA(reason) for m in MODES if m not in modes}


# --------------------------------------------------------------------------- run, events
async def events(w: World) -> None:
    d = Desk()
    o = await w.go(
        [d.lookup(), d.note()], [("lookup", {"topic": "tides"}), ("note", {"text": "high"})]
    )
    o.succeeded()
    assert o.answer == "Done. noted high", o.answer
    called = [c for c in o.called() if c != CONFIRM[0]]
    # a target run again from its input after the write's pause replays lookup's call
    assert list(dict.fromkeys(called)) == ["lookup", "note"], called
    asked = [p.tool_call.tool for p in o.pauses if p.tool_call is not None]
    assert "note" in asked and not o.custom("tool_notice"), asked  # a write asks, then runs
    assert d.ran("note") == [{"text": "high"}]
    if w.mode == "stream":
        assert [e.type for e in o.surface][-1] is RunEventType.RUN_FINISHED
    if w.mode == "agui":
        # each event's id is where its harness event is in the run's log — its attempt, then
        # its sequence in it — the same on every replica, so a reconnect anywhere resumes with
        # no gap or repeat (H-AGUI, d21c1ca; docs/surfaces.md "Several replicas"): increasing,
        # unused only for the harness events RUN_FINISHED carries (the approval's INTERRUPT)
        logged = {(e.attempt - 1) * 2**32 + e.sequence: e.type for e in o.events}
        numbers = [n for n, e in o.surface if e["type"] != "ACTIVITY_SNAPSHOT"]
        assert numbers == sorted(set(numbers)) and set(numbers) <= logged.keys(), numbers
        unsent = {kind for n, kind in logged.items() if n not in numbers}
        assert unsent == {RunEventType.INTERRUPT}, (unsent, numbers)
        # an activity line shares the number of the result it follows
        lines = [i for i, (_, e) in enumerate(o.surface) if e["type"] == "ACTIVITY_SNAPSHOT"]
        assert lines and all(o.surface[i][0] == o.surface[i - 1][0] for i in lines), lines
        assert o.surface[-1][1]["type"] == "RUN_FINISHED" and o.surface[-1][1]["result"] == o.answer
    if w.mode == "a2a":
        assert _a2a_states(o.surface)[-1] == "TASK_STATE_COMPLETED"


async def streamed_text(w: World) -> None:
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "tides"})])).succeeded()
    deltas = [e.data["delta"] for e in o.events if e.type is RunEventType.TEXT_MESSAGE_CONTENT]
    assert deltas, "no text was streamed"
    assert "".join(deltas).endswith(o.answer), ("".join(deltas), o.answer)


# --------------------------------------------------------------------------- governance
async def tiers(w: World) -> None:
    d = Desk()
    plan: list[Call] = [
        ("lookup", {"topic": "o1"}),
        ("note", {"text": "refund o1"}),
        ("refund", {"order": "o1"}),
    ]
    o = (await w.go([d.lookup(), d.note(), d.refund()], plan)).succeeded()
    asked = [p.tool_call.tool for p in o.pauses if p.tool_call is not None]
    assert asked == ["note", "refund"], asked  # the write and the irreversible call ask
    assert o.pauses[0].reason is InterruptReason.APPROVAL
    # always allow too where the memory service keeps it; never for the irreversible call
    kept = "memory" in w.switched - o.without
    write = ["once", "run", "always", "reject"] if kept else ["once", "run", "reject"]
    assert [p.option_values for p in o.pauses] == [write, ["once", "reject"]]
    assert d.ran("refund") == [{"order": "o1"}] and d.ran("note") == [{"text": "refund o1"}]
    assert o.answer == "Done. refunded o1"


async def approve_when(w: World) -> None:
    d = Desk()
    w.rules({"note": Rule("write", 'text == "big"')})
    plan: list[Call] = [("note", {"text": "small"}), ("note", {"text": "big"})]
    o = (await w.go([d.note()], plan)).succeeded()
    asked = [p.tool_call.args for p in o.pauses if p.tool_call is not None]
    if w.on:
        assert asked == [{"text": "big"}], asked  # the rule, not the tool's risk, asks
        assert 'text == "big"' in o.pauses[0].question
    else:
        assert asked == [{"text": "small"}, {"text": "big"}], asked  # no catalog: a write asks
    assert d.ran("note") == [{"text": "small"}, {"text": "big"}]


async def ask(w: World) -> None:
    d = Desk()

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.reason is InterruptReason.CHOICE:
            return "answer", "L"
        return approve_all(interrupt)

    o = (await w.go([d.size()], [("size", {"item": "shirt"})], answer=answer)).succeeded()
    [asked] = o.pauses
    assert asked.reason is InterruptReason.CHOICE and asked.options == ["S", "L"], asked
    assert asked.question == "Which size of shirt?"
    assert d.ran("size") == [{"item": "shirt", "size": "L"}]
    assert o.answer == "Done. shirt in size L", o.answer


async def ask_user_choice(w: World) -> None:
    from trellis import ask_user

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.component == "ask_user":
            return "answer", ["north", "east"]
        return approve_all(interrupt)

    args = {"question": "Which regions?", "options": ["north", "east"], "multiple": True,
            "recommended": "north", "why": "your last choice"}  # fmt: skip
    o = (await w.go([ask_user()], [("ask_user", args)], answer=answer)).succeeded()
    [asked] = o.pauses
    assert asked.multiple and asked.options == [
        Option(value="north", description="your last choice", recommended=True),
        "east",
    ], asked
    assert o.answer == 'Done. ["north", "east"]', o.answer
    if w.adapter in OWN_ASK:  # nothing declared, a run a person reads: its own AskUserQuestion
        _attended(w)
        regions = [{"question": "Which regions?", "multiSelect": True, "options": [
            {"label": "north (Recommended)", "description": "your last choice"},
            {"label": "east", "description": ""}]}]  # fmt: skip
        north = "north (Recommended)"  # an option is its label, as the model wrote it
        o = (await w.go([], [], answer=_any([north, "east"]),
                        target=_own_asker(w, 1, regions))).succeeded()  # fmt: skip
        [asked] = o.pauses
        assert asked.multiple and asked.options == [
            Option(value=north, description="your last choice", recommended=True),
            "east",
        ], asked
        assert _read(w, 1, o, "Which regions?") == f"{north}, east", o.answer


async def ask_user_tool(w: World) -> None:
    from trellis import ask_user

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.component == "ask_user":
            return "answer", "2026-11-05"
        return approve_all(interrupt)

    plan: list[Call] = [("ask_user", {"question": "Which day?", "kind": "date"})]
    o = (await w.go([ask_user()], plan, answer=answer)).succeeded()
    [asked] = o.pauses
    assert asked.props == {"kind": "date", "options": []}, asked
    assert asked.question == "Which day? (a date, YYYY-MM-DD)"  # what plain chat reads
    assert asked.expects == {"anyOf": [{"type": "string", "format": "date"}, {"type": "string"}]}
    assert o.answer == "Done. 2026-11-05", o.answer


async def ask_user_form(w: World) -> None:
    """Several values in one question: one pause, a form of the fields with the remembered
    values filled in, one object back."""
    from trellis import ask_user

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.component == "ask_user":
            return "answer", {"supplier": "SUP-07"}
        return approve_all(interrupt)

    fields = [{"name": "units", "kind": "number", "default": 200, "why": "your last order"},
              {"name": "supplier", "options": ["SUP-04", "SUP-07"], "default": "SUP-04"}]  # fmt: skip
    plan: list[Call] = [("ask_user", {"question": "Confirm the order.", "fields": fields})]
    o = (await w.go([ask_user()], plan, answer=answer)).succeeded()
    [asked] = o.pauses
    assert asked.props is not None and asked.props["kind"] == "form", asked
    assert [f["name"] for f in asked.props["fields"]] == ["units", "supplier"]
    assert asked.expects is not None and asked.expects["properties"]["units"]["default"] == 200
    assert o.answer == 'Done. {"units": 200, "supplier": "SUP-07"}', o.answer
    if w.adapter in OWN_ASK:  # nothing declared, a run a person reads: its own, one form
        _attended(w)
        both = [{"question": "units", "options": [
                    {"label": "200 (Recommended)", "description": "your last order"},
                    {"label": "400", "description": ""}]},
                {"question": "supplier", "options": [
                    {"label": "SUP-04 (Recommended)", "description": ""},
                    {"label": "SUP-07", "description": ""}]}]  # fmt: skip
        kept = "200 (Recommended)"  # the remembered value, recommended: the form's default
        o = (await w.go([], [], answer=_any({"units": kept, "supplier": "SUP-07"}),
                        target=_own_asker(w, 1, both))).succeeded()  # fmt: skip
        [asked] = o.pauses  # several values asked at once: one question, a form
        assert asked.expects is not None and list(asked.expects["properties"]) == [
            "units", "supplier"], asked.expects  # fmt: skip
        assert asked.expects["properties"]["units"]["default"] == kept, asked.expects
        assert _read(w, 1, o, "units") == kept and _read(w, 1, o, "supplier") == "SUP-07"


#: An agent's question with two options, as each asks it: ``ask_user``'s arguments, and its
#: own ``AskUserQuestion``'s (Claude's and Kimi's: one question, an option a label).
SUPPLIERS: Final = ["SUP-04 (Lyon Mills)", "SUP-07 (Prato Knit)"]
WHICH: Final = "Which supplier?"


#: The answers a person may give, and what the model reads of each: an option handed back
#: (its case and spacing aside) is that option; anything else their words, never refused and
#: never read as an option ("SUP-04", "not SUP-04", "the second one" are the model's to read).
IN_WORDS: Final = [
    (" sup-04  (LYON mills) ", "SUP-04 (Lyon Mills)"),
    *((said, said) for said in ("SUP-04", "not SUP-04", "the second one", "neither")),
]


#: The adapters whose framework has a question tool of its own (``AskUserQuestion``): the run's
#: one ask where its agent declares no ``ask_user`` and a person reads the run (a declared
#: ``ask_user`` is the one ask on every adapter, theirs not offered beside it).
OWN_ASK: Final = ("claude", "kimi")


def _attended(w: World) -> None:
    """Every run of the cell from here on is one a person reads (``Runtime.attended``): the
    framework's own question is asked there."""
    from trellis.harness.runtime import Runtime

    w.monkeypatch.setattr(Runtime, "attended", property(lambda run: run.scheduled is None))


def _any(given: Any) -> Answering:
    """An answer of ``given`` to the agent's question, every approval approved."""

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.reason is InterruptReason.APPROVAL:
            return approve_all(interrupt)
        return "answer", given

    return answer


#: One question of a framework's own ``AskUserQuestion`` call, as Claude's takes it: its words,
#: its options (a ``label`` and a ``description`` each, ``(Recommended)`` ending the one
#: recommended) and whether several may be picked (``multiSelect``; Kimi's ``multi_select``).
Own = dict[str, Any]


def _own_args(asked: Sequence[Own], several: str) -> dict[str, Any]:
    """``AskUserQuestion``'s arguments asking ``asked``, several picks named ``several``."""
    return {"questions": [{"header": "Q", **{k: v for k, v in q.items() if k != "multiSelect"},
                           several: bool(q.get("multiSelect"))} for q in asked]}  # fmt: skip


def _own_asker(
    w: World, n: int, asked: Sequence[Own] | None = None, again: Sequence[Own] | None = None
) -> Any:
    """The agent under test asking with its own ``AskUserQuestion`` after the cell's plan (the
    ``elsewhere`` mode's first call) — ``asked`` (else :data:`WHICH` of :data:`SUPPLIERS`),
    worded ``again`` when it makes the call again after the pause: Claude's scripted CLI (each
    answer it read kept in ``asked-<n>.jsonl``), Kimi itself on an endpoint that asks until it
    reads an answer."""
    asked = list(asked) if asked is not None else _own_question()
    again = list(again) if again is not None else asked

    async def target(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
        if w.adapter == "kimi":
            return await _kimi_asker(h, w, plan, asked, again), tools
        from claude_agent_sdk import ClaudeAgentOptions

        from tests.support.adapters import CLI

        asking = {"builtin": "AskUserQuestion", "args": _own_args(asked, "multiSelect"),
                  "again": _own_args(again, "multiSelect")}  # fmt: skip
        script = [*({"tool": t, "args": a} for t, a in plan), asking, {"text": "Done."}]
        env = {
            "FAKE_CLAUDE_SCRIPT": json.dumps(script),
            "FAKE_CLAUDE_RECORD": str(w.tmp / f"cli-asks-{n}.json"),
            "FAKE_CLAUDE_BUILTINS": str(w.tmp / f"asked-{n}.jsonl"),
        }
        options = ClaudeAgentOptions(
            cli_path=CLI, system_prompt="You work.", env=env, sandbox={"enabled": True}
        )
        return options, tools

    return target


def _own_question() -> list[Own]:
    """:data:`WHICH` of :data:`SUPPLIERS`, one pick."""
    return [{"question": WHICH, "options": [{"label": s, "description": ""} for s in SUPPLIERS]}]


async def _kimi_asker(
    h: Harness, w: World, plan: list[Call], asked: Sequence[Own], again: Sequence[Own]
) -> Any:
    """Kimi Code on an endpoint that makes the plan's calls, then asks with its own
    ``AskUserQuestion`` — ``again`` while it has no answer (a pause cuts its call short) — and
    answers with what it read: the answer, or the person's words it was told."""
    from tests.support.adapters import allow_host
    from tests.support.kimi import PlannedEndpoint, kimi_name, kimi_target, result_text, text_of

    def turn(body: dict[str, Any]) -> Any:
        messages = body["messages"]
        told = [text_of(m.get("content")) for m in messages if m.get("role") == "user"]
        results = [result_text(m.get("content")) for m in messages if m.get("role") == "tool"]
        for said in told:
            if "The user answered your question" in said:
                return "Done. " + said[said.index("The user answered your question") :]
        if results and ANSWERS.search(results[-1]):
            return "Done. " + results[-1]
        if len(results) < len(plan):
            return (kimi_name(plan[len(results)][0]), plan[len(results)][1])
        made = again if len(results) > len(plan) else asked  # made again after the pause
        return ("AskUserQuestion", _own_args(made, "multi_select"))

    endpoint = await PlannedEndpoint(turns=turn).attached()
    allow_host(h)
    return kimi_target(endpoint, w.tmp / f"kimi-asks-{len(w.outcomes)}")


#: An answer in the result of Kimi's ``AskUserQuestion`` (its ``answers``, not empty).
ANSWERS: Final = re.compile(r'"answers":\s*\{\s*"')


def _read(w: World, n: int, o: Any, question: str = WHICH) -> str:
    """What the agent's model read of the person's answer to ``question``: the question
    tool's result."""
    if w.adapter == "claude":
        lines = (w.tmp / f"asked-{n}.jsonl").read_text().splitlines()
        return json.loads(lines[-1])["args"]["answers"][question]
    said = str(o.answer).removeprefix("Done. ")
    if w.adapter == "kimi":
        picked = re.search(re.escape(json.dumps(question)) + r':\s*"([^"]*)"', said)
        told = f'The user answered your question "{question}" with: '
        return said.removeprefix(told) if picked is None else picked[1]
    return said


async def answered_in_words(w: World) -> None:
    """One rule for every answer to every agent's question, on every adapter: ``ask_user``'s,
    Claude's and Kimi's own ``AskUserQuestion``. An option handed back in another case or
    spacing is that option; any other answer reaches the model as the person's words — never
    refused, never read as an option it does not name."""
    from trellis import ask_user

    # each answer is a run of its own: Kimi's (a process each) takes two of them within the
    # cell's time, an option handed back and words that name one (every answer: test_acp.py)
    answers = [IN_WORDS[0], IN_WORDS[2]] if w.adapter == "kimi" else IN_WORDS
    if w.adapter in OWN_ASK:  # their own question is asked in a run a person reads
        _attended(w)
    for n, (given, read) in enumerate(answers):

        def answer(interrupt: Any, given: str = given) -> tuple[str, Any]:
            if interrupt.reason is InterruptReason.APPROVAL:
                return approve_all(interrupt)
            return "answer", given

        if w.adapter in ("claude", "kimi"):
            o = await w.go([], [], answer=answer, target=_own_asker(w, n))
        else:
            asking = {"question": WHICH, "options": SUPPLIERS}
            o = await w.go([ask_user()], [("ask_user", asking)], answer=answer)
        o.succeeded()
        [asked] = o.pauses
        assert [x if isinstance(x, str) else x.value for x in asked.options] == SUPPLIERS
        assert _read(w, n, o) == read, (given, o.answer)


async def ask_user_offered(w: World) -> None:
    """A chat front end's run is given ``ask_user`` with nothing declared, unless it is without
    it (``without=["ask"]``). Claude Code and Kimi Code ask with their own question tool (the
    run's question too): no second one."""
    if w.adapter in ("claude", "kimi") or not w.on:
        (await w.go([Desk().lookup()], [("lookup", {"topic": "x"})])).succeeded()
        assert offered_names(w) or w.adapter == "function", "the agent was never given tools"
        assert "ask_user" not in offered_names(w), offered_names(w)
        return

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.component == "ask_user":
            return "answer", "2026-11-05"
        return approve_all(interrupt)

    plan: list[Call] = [("ask_user", {"question": "Which day?", "kind": "date"})]
    o = (await w.go([], plan, answer=answer)).succeeded()
    [asked] = o.pauses
    assert asked.component == "ask_user" and asked.props == {"kind": "date", "options": []}
    assert o.answer == "Done. 2026-11-05", o.answer


async def ask_once(w: World) -> None:
    from trellis import ask_user

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.component == "ask_user":
            return "answer", "Friday"
        return approve_all(interrupt)

    # a model asked for the step again words its call anew (a framework not resumed in place)
    asking = Reworded({"question": "Which day?"}, again={"question": "What day should it be?"})
    o = (await w.go([ask_user()], [("ask_user", asking)], answer=answer)).succeeded()
    [asked] = o.pauses  # the call made again is the one the person answered: asked once
    assert asked.question == "Which day?", asked
    assert o.answer == "Done. Friday", o.answer
    if w.adapter in OWN_ASK:  # nothing declared, a person reads: its own, worded anew
        _attended(w)

        def day(said: str) -> list[Own]:
            return [{"question": said, "options": [
                {"label": d, "description": ""} for d in ("Friday", "Monday")]}]  # fmt: skip

        o = (await w.go([], [], answer=_any("Friday"),
                        target=_own_asker(w, 1, day("Which day?"),
                                          again=day("What day should it be?")))).succeeded()  # fmt: skip
        [asked] = o.pauses  # the call made again is the one the person answered: asked once
        assert asked.question.startswith("Which day?"), asked
        # Kimi's model reads the answer under its question as it worded it again (its form's
        # own keys); Claude's AskUserQuestion runs with the answers of the question asked
        worded = "What day should it be?" if w.adapter == "kimi" else "Which day?"
        assert _read(w, 1, o, worded) == "Friday", o.answer


async def reject(w: World) -> None:
    d = Desk()

    def answer(interrupt: Any) -> tuple[str, Any]:
        return "reject", "not this order"

    o = (await w.go([d.refund()], [("refund", {"order": "o1"})], answer=answer)).succeeded()
    assert len(o.pauses) == 1 and d.ran("refund") == []  # rejected: never ran
    assert "not this order" in o.text, o.answer  # the model read why


async def native_approval(w: World) -> None:
    d = Desk()
    note = d.note()

    async def target(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
        if w.adapter in ("openai_agents", "openai_sandbox"):

            @function_tool(needs_approval=True)
            async def send(order: str) -> str:
                d.done.append(("send", {"order": order}))
                return f"sent {order}"

            if w.adapter == "openai_sandbox":
                given = [Shell()]
                return SandboxAgent(
                    name="sender", model=GroupedModel(plan), tools=[send], capabilities=given
                ), tools
            return OpenAIAgent(name="sender", model=GroupedModel(plan), tools=[send]), tools
        model = GroupedChatModel(plan=[], steps=list(plan))
        if w.adapter == "middleware":  # the run's tools per call, the checkpoint in the run
            gate = HumanInTheLoopMiddleware(interrupt_on={"note": True})
            ours = middleware()
            graph = create_agent(model, middleware=[gate, *ours], checkpointer=RunCheckpointer())
            return graph, tools
        native = await native_tools(h, *tools, framework=w.adapter)
        if w.adapter == "deepagents":
            from deepagents import create_deep_agent

            graph = create_deep_agent(
                model=model, tools=native, interrupt_on={"note": True}, checkpointer=InMemorySaver()
            )
            return graph, tools
        graph = create_agent(
            model,
            tools=native,
            middleware=[HumanInTheLoopMiddleware(interrupt_on={"note": True})],
            checkpointer=InMemorySaver(),
        )
        return graph, tools

    name = "send" if w.adapter in ("openai_agents", "openai_sandbox") else "note"
    args = {"order": "o9"} if name == "send" else {"text": "o9"}
    o = (await w.go([note], [(name, args)], target=target)).succeeded()
    assert [p.tool_call.tool for p in o.pauses if p.tool_call] == [name]
    assert len(d.done) == 1, d.done  # approved, ran once, continued in place


# --------------------------------------------------------------------------- the journal
async def journal(w: World) -> None:
    d = Desk()
    plan: list[Call] = [("note", {"text": "a"}), ("refund", {"order": "o1"})]
    o = (await w.go([d.note(), d.refund()], plan)).succeeded()
    assert d.ran("note") == [{"text": "a"}], d.done  # replayed after the pause, not run again
    assert d.ran("refund") == [{"order": "o1"}]
    assert o.answer == "Done. refunded o1"


async def large_journal(w: World) -> None:
    d = Desk()
    plan: list[Call] = [("export", {"rows": 3}), ("refund", {"order": "o1"})]
    o = (await w.go([d.export(), d.refund()], plan)).succeeded()
    assert d.ran("export") == [{"rows": 3}], len(d.done)  # kept in segments, replayed
    assert o.answer == "Done. refunded o1"


# --------------------------------------------------------------------------- reliability
async def read_timeout(w: World) -> None:
    d = Desk()
    o = (await w.go([d.slow()], [("slow", {"sku": "A"})])).succeeded()
    assert o.answer == "Done. slow timed out after 0.05s", o.answer
    assert [r["status"] for r in o.results("slow")] == ["timeout"]


async def unknown_outcome(w: World) -> None:
    d = Desk()
    o = (await w.go([d.transfer()], [("transfer", {"amount": 5})])).succeeded()
    assert o.text.endswith(UNKNOWN), o.answer
    assert d.ran("transfer") == [{"amount": 5}]  # once: a write is never tried again
    assert [r["status"] for r in o.results("transfer")] == ["timeout"]


async def retries(w: World) -> None:
    d = Desk()
    o = (await w.go([d.quote()], [("quote", {"sku": "A-1"})])).succeeded()
    assert o.answer == "Done. A-1 costs 7" and d.quotes == 3, (o.answer, d.quotes)


async def idempotency(w: World) -> None:
    d = Desk()
    o = (await w.go([d.note()], [("note", {"text": "x"})])).succeeded()
    [key] = d.keys
    assert key is not None and key.startswith(f"{o.run_id}:"), key


#: How long ``cancel`` waits for the run to reach its tool, at most (it cancels it there): a
#: guard against a run that never gets there, not a measure — Kimi Code in ``elsewhere`` starts
#: twice before it does (a second or two each, several on a loaded CI runner).
STARTED_SECONDS: Final = 30.0


async def cancel(w: World) -> None:
    d = Desk()

    async def cancelling(run_id: str) -> None:
        await asyncio.wait_for(d.started.wait(), STARTED_SECONDS)
        await w.cancel(run_id, "a duplicate")

    # the tool waits until the cancel stops it (at most the guard): a fixed second let a cancel
    # a loaded runner delivered later (A2A's tasks/cancel round trip) land after the run ended
    o = await w.go(
        [d.wait(at_most=STARTED_SECONDS)], [("wait", {"seconds": 30})], during=cancelling
    )
    assert o.status is RunStatus.CANCELLED, (o.status, o.record.error)
    assert d.ran("wait") == []  # stopped while it waited
    finished = [e for e in o.events if e.type is RunEventType.RUN_FINISHED]
    assert finished[-1].outcome is not None and finished[-1].outcome.value == "cancelled"


#: The run time limit of ``run_timeout``: an hour, which the wall clock never reaches in a cell
#: (the cell fails first, ``RUN_LIMIT_SECONDS``). It runs out where the cell means it to, in
#: ``hold`` — which the model asked for — because ``hold`` lets it pass as it starts
#: (``RunClocks.run_out``): never before, however long a loaded runner takes to reach the tool
#: (graph builds, Kimi Code starting, the hand-off to another process). A limit of seconds on
#: the wall clock ran out there first on loaded CI runners, whatever margin it was given.
RUN_LIMIT: Final = 3600.0


async def run_timeout(w: World) -> None:
    d = Desk()
    o = await w.go([d.hold(w.clocks.run_out)], [("hold", {})], run_timeout=RUN_LIMIT)
    if o.status is not RunStatus.TIMEOUT:
        raise NotTimedOut((o.status, o.record.error))
    assert o.record.error is not None and o.record.error.code == "run_timeout", o.record.error
    assert o.record.timeout_seconds == RUN_LIMIT, o.record.timeout_seconds
    # the limit ran out where the cell means it to: in the tool, which the model asked for
    assert d.started.is_set() and d.ran("hold") == [], (d.started.is_set(), d.done)


# --------------------------------------------------------------------------- sub-agents
def _researcher(w: World, d: Desk, process: int = 0) -> Any:
    async def research(input: str, agent: Runtime) -> str:
        """Research a topic and report what was found."""
        return str(await agent.tools.call("lookup", topic=input))

    h = w.harness(process)
    found = h.agents.get("research")  # another process's copy: wrapped once in each
    return found or arm(h.wrap(research, id="research"), [d.lookup()])


async def subagent_parent(w: World) -> None:
    d = Desk()
    child = _researcher(w, d)
    o = (await w.go([child], [("research", {"message": "tides"})])).succeeded()
    assert o.answer == "Done. facts about tides", o.answer
    kids = [r for r in w.store._runs.values() if r.parent_run_id == o.run_id]
    assert [k.status for k in kids] == [RunStatus.SUCCESS], kids
    assert kids[0].user_id == USER and kids[0].output == "facts about tides"


async def subagent_child(w: World) -> None:
    d = Desk()
    child = await w.agent([d.lookup()], [("lookup", {"topic": "tides"})], name="research")
    o = await w.go([child], [("research", {"message": "tides"})], parent="function")
    o.succeeded()
    assert o.answer == "Done. Done. facts about tides", o.answer
    kids = [r for r in w.store._runs.values() if r.parent_run_id == o.run_id]
    assert [k.agent_id for k in kids] == [child.id] and kids[0].status is RunStatus.SUCCESS


# --------------------------------------------------------------------------- parallel calls
def _parallel_target(w: World):
    async def target(h: Harness, tools: list[Any], plan: list[Step]) -> tuple[Any, list[Any]]:
        if w.adapter in ("react", "react_deep"):
            files = default_files() if w.adapter == "react_deep" else None
            return ReAct(system_prompt="You work.", model=GroupedChat(plan), backend=files), tools
        if w.adapter in ("openai_agents", "openai_sandbox"):
            grouped = GroupedModel(plan)
            if w.adapter == "openai_sandbox":  # the SDK's shell, its sandbox on h.wrap
                agent = SandboxAgent(name="worker", model=grouped, capabilities=[Shell()])
            else:
                agent = OpenAIAgent(name="worker", model=grouped)
            return agent, tools
        if w.adapter == "kimi":  # a planned endpoint takes grouped steps itself
            return await BUILDERS["kimi"](h, tools, w.tmp, plan)  # type: ignore[arg-type]
        model = GroupedChatModel(plan=[], steps=list(plan))
        if w.adapter == "middleware":
            graph = create_agent(model, middleware=middleware(), checkpointer=RunCheckpointer())
            return graph, tools
        native = await native_tools(h, *tools, framework=w.adapter)
        if w.adapter == "deepagents":
            from deepagents import create_deep_agent

            return create_deep_agent(model=model, tools=native), tools
        return create_agent(model, tools=native), tools

    return target


async def parallel_reads(w: World) -> None:
    d = Desk()
    step: list[Call] = [("pa", {"key": "1"}), ("pa", {"key": "2"})]
    o = await w.go([d.parallel("pa", "read")], [step], target=_parallel_target(w))  # type: ignore[list-item]
    o.succeeded()
    assert sorted(a["key"] for a in d.ran("pa")) == ["1", "2"]
    assert d.overlapped, "the two reads of one turn ran one after the other"


async def parallel_writes(w: World) -> None:
    d = Desk()
    step: list[Call] = [("pw", {"key": "1"}), ("pw", {"key": "2"})]
    o = await w.go([d.parallel("pw", "write")], [step], target=_parallel_target(w))  # type: ignore[list-item]
    o.succeeded()
    assert [a["key"] for a in d.ran("pw")] == ["1", "2"]  # in the order the model made them
    assert not d.overlapped, "two writes of one turn ran at the same time"


async def repeated_calls(w: World) -> None:
    from trellis.harness.governance import decision

    # the repeats are the subject, not the write's approval (``writes_unasked``)
    w.monkeypatch.setitem(decision.ACTIONS, "write", decision.Action.ANNOUNCE)
    d = Desk()
    step: list[Call] = [("pw", {"key": "1"}), ("pw", {"key": "2"})] + [("pw", {"key": "1"})] * 2
    o = await w.go([d.parallel("pw", "write")], [step], target=_parallel_target(w))  # type: ignore[list-item]
    o.succeeded()
    assert sorted(a["key"] for a in d.ran("pw")) == ["1", "2"]  # the repeats did not run
    assert o.answer.startswith("Done. Same call as "), o.answer  # what the model read last


# --------------------------------------------------------------------------- context
#: The report a large-result scenario reads: past ``tools.results.MAX_CHARS``, one line.
LARGE_REPORT: Final = 100_000


#: The owner's shape: a plan's rows one object deeper than a row field (``plans.<id>.allocation.
#: rows``) are no child table yet, so a reference to them names no table.
OWNER_SHAPE: Final = Gap(
    "H1", "a nested result's rows one object below a row (plans.<id>.allocation.rows) are no table"
)
#: Where the large-result -> UI flow (``F26v*``, ``tests/matrix/views.py``) does not apply.
VIEW_NA: Final[dict[str, Note]] = {
    "function": NA("a function target gets the whole result: it has no context to fill"),
    "react_deep": DEEP_AGENTS_KEEP_IT,
    "deepagents": DEEP_AGENTS_KEEP_IT,
}


async def large_result(w: World) -> None:
    """The model reads a preview naming one path where the whole result is: a name under
    ``/large_tool_results/`` where the tools that read it are the harness's or the
    framework's, or, for a CLI (Claude, Kimi) whose own tools open files, a file at that path
    on the CLI's disk holding all of it while the run works (removed as it ends:
    ``query.let_go``)."""
    d = Desk()
    held: dict[str, str] = {}  # each told file as it is once the run wrote it (``on_disk``)
    writing = query.on_disk

    def written(kept: str, text: str, runtime: Any = None) -> None:
        writing(kept, text, runtime)
        told = query.told_path(kept, runtime)
        if told != kept:
            held[told] = Path(told).read_text()

    w.monkeypatch.setattr(query, "on_disk", written)
    o = (await w.go([d.report(LARGE_REPORT)], [("report", {"name": "q3"})])).succeeded()
    text = "".join(f"{n:04d}" for n in range(LARGE_REPORT // 4 + 1))[:LARGE_REPORT]
    told = set(re.findall(rf"[^\s\"'`(]*(?:{KEPT_PREFIX}|/{KEPT_FOLDER}/)[^\s\"'`),;]+", o.text))
    assert len(told) == 1, f"the model read all {len(o.text)} characters: {told}"
    (path,) = told
    if not path.startswith(KEPT_PREFIX):
        assert path.endswith(f"/{KEPT_FOLDER}/{content_key('result', text)}"), path
        assert held.get(path) == text, path
    assert len(o.text) < 25_000


def offered_once_kept(w: World, *readers: str) -> None:
    """Each of ``readers`` was offered to the model under test once the result was kept: at a
    model call after its first (the one the result came back to). Where the matrix's model log
    records what a model was offered (the LangChain and OpenAI Agents models, ``ReAct``'s
    gateway model); Claude's and Kimi's tools are their CLI's."""
    offers = [names for _, names in w.models.calls if names]
    if not offers:
        return
    for reader in readers:
        assert any(reader in names for names in offers[1:]), (reader, offers)


async def large_result_read(w: World) -> None:
    """The kept result read to its last part (``read_file`` from an offset): every part is
    within reach, not only the preview's head and tail."""
    d = Desk()
    report = d.report(LARGE_REPORT)
    text = "".join(f"{n:04d}" for n in range(LARGE_REPORT // 4 + 1))[:LARGE_REPORT]
    path = f"/large_tool_results/{content_key('result', text)}"
    last = LARGE_REPORT // MAX_LINE - 1  # a 100,000-character line read in parts of 5,000
    plan: list[Call] = [
        ("report", {"name": "q3"}),
        ("read_file", {"file_path": path, "offset": last}),
    ]
    o = (await w.go([report], plan)).succeeded()
    assert o.text.endswith(text[-MAX_LINE:]), o.text[:200]
    offered_once_kept(w, "read_file")


async def large_result_query(w: World) -> None:
    """The kept result queried with read-only SQL (``query_result``): computed over all of it,
    with no sandbox — the model adds nothing up itself."""
    d = Desk()
    text = "".join(f"{n:04d}" for n in range(LARGE_REPORT // 4 + 1))[:LARGE_REPORT]
    path = f"/large_tool_results/{content_key('result', text)}"
    sql = "SELECT length(line) AS n, substr(line, -8) AS tail FROM result"
    plan: list[Call] = [
        ("report", {"name": "q3"}),
        ("query_result", {"file_path": path, "sql": sql}),
    ]
    o = (await w.go([d.report(LARGE_REPORT)], plan)).succeeded()
    assert o.text.endswith(f"n,tail\n{LARGE_REPORT},{text[-8:]}"), o.text[:200]
    offered_once_kept(w, "read_file", "query_result")


async def context_management(w: World) -> None:
    d = Desk()

    async def target(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
        model = PlannedChat(plan)
        files = default_files() if w.adapter == "react_deep" else None
        return ReAct(
            system_prompt="You read.", model=model, context_window=6000, backend=files
        ), tools

    plan: list[Call] = [("report", {"name": f"r{n}"}) for n in range(6)]
    o = (await w.go([d.report(2000)], plan, target=target)).succeeded()
    assert "result cleared to keep the context small" in w.said(), "nothing was cleared"
    assert len(d.ran("report")) == 6 and o.answer.startswith("Done. ")


#: a long description: fifty of these do not fit a 4,096-token window
CROWDED: Final = "Archives one record of the many systems this company keeps, by its key. " * 40


async def fits_the_window(w: World) -> None:
    """A request over the window is made to fit — the tools narrowed and compacted first, the
    tool the plan needs kept — and the run says so; it never fails for its size."""
    d = Desk()

    def archive(n: int) -> Any:
        said = f"System {n}: {CROWDED}"
        return tool(lambda key: key, name=f"archive_{n}", description=said, side_effects="read")

    async def target(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
        if w.adapter == "middleware":
            fits = middleware(context_window=4096)
            graph = create_agent(
                PlannedChatModel(plan=plan), middleware=fits, checkpointer=RunCheckpointer()
            )
            return graph, tools
        files = default_files() if w.adapter == "react_deep" else None
        return ReAct(
            system_prompt="You read.", model=PlannedChat(plan), context_window=4096, backend=files
        ), tools

    crowd = [d.lookup(), *(archive(n) for n in range(50))]
    o = (await w.go(crowd, [("lookup", {"topic": "tides"})], target=target)).succeeded()
    fitted = [c for c in o.custom(WARNING) if c.get("code") == "context_fit"]
    assert fitted and "tools" in fitted[0]["message"], fitted
    assert d.ran("lookup") and o.answer == "Done. facts about tides", o.answer


# --------------------------------------------------------------------------- memory
async def push(w: World) -> None:
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "contact"})])).succeeded()
    told = w.memory_service.context_text
    if w.adapter == "function":
        return  # its code reads agent.context (no model); the event is checked for every run
    if w.on:
        assert told in w.said(), "the context never reached the model"
    else:
        assert told not in w.said()
    assert o.answer == "Done. facts about contact"


async def abstains(w: World) -> None:
    """Memory with nothing for the question (``evidence_status`` INSUFFICIENT) and no tool
    hinted with confidence: the note that says so — name what is missing, offer to look it
    up — reaches the model with the context, in every adapter."""
    w.memory_service.evidence_status = "INSUFFICIENT"
    w.memory_service.top_confidence = 0.3  # under HINT_FLOOR: no tool answers it for sure
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "contact"})])).succeeded()
    note = ABSTAIN_NOTES["INSUFFICIENT"]
    if w.on:
        assert json.dumps(note)[1:-1] in w.said() or note in w.said(), "the note never arrived"
    else:
        assert "## Memory" not in w.said()
    assert o.answer == "Done. facts about contact"


async def asking_note(w: World) -> None:
    """When to ask: the note reaches the model with the memory context, and — memory on or
    off — wherever the model has a question tool (``ask_user``, offered by itself to a chat
    front end's run; Claude's and Kimi's own ``AskUserQuestion``, in a run a person reads: a
    chat front end's), said once; with neither, never. How to use ``ask_user`` only where it is
    offered (``agent.asking_note``)."""
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "contact"})])).succeeded()
    asks_user = any("ask_user" in names for names in w.models.offered())
    offered = (w.adapter in ("claude", "kimi") and w.mode == "agui") or asks_user
    if w.on or offered:
        note = agent_notes.asking_note(asks_user)
        assert json.dumps(note)[1:-1] in w.said() or note in w.said(), "no note arrived"
        assert (HOW_TO_ASK in w.said() or json.dumps(HOW_TO_ASK)[1:-1] in w.said()) is asks_user
        assert _first_said(w).count("## Asking the user") == 1, "said more than once"
    else:
        assert "## Asking the user" not in w.said()
    assert o.answer == "Done. facts about contact"


async def asking_note_offered(w: World) -> None:
    """Memory or none, a model given a question tool is told when and how to ask (its
    ``ask_user`` declared; Claude's and Kimi's own ``AskUserQuestion``), once."""
    from trellis import ask_user

    o = (await w.go([ask_user(), Desk().lookup()], [("lookup", {"topic": "x"})])).succeeded()
    assert json.dumps(ASKING)[1:-1] in w.said() or ASKING in w.said(), "no note arrived"
    assert _first_said(w).count("## Asking the user") == 1, "said more than once"
    assert o.answer == "Done. facts about x"


def _first_said(w: World) -> str:
    """What the first model request of the cell was sent (Claude's CLI: what it started with
    and its prompt's context; Kimi's: its endpoint's first request)."""
    from tests.support.kimi import attached_endpoints

    if w.models.calls:
        return w.models.calls[0][0]
    if w.claude_records():
        return json.dumps(w.claude_records()[0])
    first = next(e for e in attached_endpoints() if e.requests)
    return json.dumps(first.requests[0]["messages"])


async def push_function(w: World) -> None:
    async def target(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
        async def reads(input: str, agent: Runtime) -> str:
            for name, args in plan:
                await agent.tools.call(name, **args)
            return str(agent.context)

        return reads, tools

    o = (await w.go([Desk().lookup()], [], target=target)).succeeded()
    assert (w.memory_service.context_text in o.text) is w.on, o.answer


#: what the memory service learned for the task, as the context carries it
LEARNED: Final = "- answer-a-lookup: lookup (worked 100% of 3 runs)"


async def learned(w: World) -> None:
    """The skills the agent learned reach it with the context, whatever its toolbox size: one
    tool here, below the tool-hint threshold."""
    w.memory_service.learned_skills = LEARNED
    if w.adapter == "function":

        async def target(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
            async def reads(input: str, agent: Runtime) -> str:
                return str(agent.context)

            return reads, tools

        o = (await w.go([Desk().lookup()], [], target=target)).succeeded()
        assert (LEARNED in o.text) is w.on, o.answer
        return
    (await w.go([Desk().lookup()], [("lookup", {"topic": "contact"})])).succeeded()
    assert (LEARNED in w.said()) is w.on, "the learned skills never reached the model"


async def pull(w: World) -> None:
    d = Desk()
    if not w.on:
        o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
        offered = {n for names in w.models.offered() for n in names}
        if offered & set(MEMORY_TOOLS):
            raise OffButOffered(sorted(offered & set(MEMORY_TOOLS)))
        return
    # memories and what was said (here and in the user's earlier conversations), as given
    search = {"query": "contact", "kinds": ["memory", "message"]}
    o = (await w.go([d.lookup()], [("memory_search", search)])).succeeded()
    assert "the user prefers email" in o.text, o.answer
    # the agent's own search reaches the service as the model sent it, once, and nothing else
    # does but the harness's own read of the user's previous conversation (known by its args)
    [searched] = w.memory_service.agent_tool_calls()
    assert searched.path["name"] == "memory_search" and searched.body["args"] == search


async def chat_schedules(w: World) -> None:
    """A user schedules a task in chat, and lists it, in every adapter: the built-in tools keep
    it as the user's, its time checked (``schedules.py``)."""
    if not w.on:
        await schedules_not_offered(w)
        return
    asked = {"task": "check stock of A-1", "when": "0 8 * * 1", "condition": "under 5"}
    plan: list[Call] = [("schedule_task", asked), ("list_schedules", {})]
    o = (await w.go([Desk().lookup()], plan)).succeeded()
    [made] = [s for s in w.store._schedules.values() if TASK in s.metadata]
    assert made.on_behalf_of == USER and made.cadence == "0 8 * * 1", made
    assert made.metadata[TASK]["condition"] == "under 5"
    assert "check stock of A-1" in o.text, o.answer


async def own_runs(w: World) -> None:
    """In a new chat, the user's runs in three other chats — one at work, one waiting on an
    approval, one done — are each listed with how it stands, in every adapter (``list_runs``,
    ``own_runs.py``), memory on or off; the done one with the start of its answer, from the run
    store alone (memory off, nothing of a run is left to memory)."""
    if not w.on:
        await schedules_not_offered(w)
        return
    agent_id = f"{w.feature.id.lower()}.{w.adapter}.{w._agents + 1}"  # the agent go() wraps
    tenant = await w.harness(0)._tenant()
    await three(w.store, tenant=tenant, agent_id=agent_id, user=USER)
    o = (await w.go([Desk().lookup()], [("list_runs", {})])).succeeded()
    for asked, chat in (WORKING, WAITING, DONE):
        assert asked in o.text and chat in o.text, o.answer
    assert APPROVAL in o.text, o.answer
    assert all(f'"status": "{s}"' in o.text for s in ("running", "waiting", "done")), o.answer
    assert ANSWERED in o.text and '"open": "1 running, 1 waiting"' in o.text, o.answer


def offered_names(w: World) -> set[str]:
    """Every tool a model of the cell was offered (Claude's and Kimi's: the run's tools)."""
    return {n for names in [*w.models.offered(), *w.claude_offered] for n in names}


async def schedules_not_offered(w: World) -> None:
    """Without the schedule tools (``without=["runs"]``): a run is offered none of them,
    nor ``list_runs``, and works on."""
    o = (await w.go([Desk().lookup()], [("lookup", {"topic": "x"})])).succeeded()
    assert o.answer == "Done. facts about x", o.answer
    assert offered_names(w) or w.adapter == "function", "the model was never offered anything"
    assert not offered_names(w) & {*(s.name for s in SCHEDULE_SPECS), LIST_RUNS}, offered_names(w)
    assert not [s for s in w.store._schedules.values() if TASK in s.metadata]


#: The shell the harness gives an agent by itself, as its framework takes it: ``ReAct``'s and a
#: Deep Agents graph's ``execute`` on the run's working folder, the OpenAI Agents SDK's own
#: ``ShellTool`` (``shell``, a hosted tool: a model that takes them) in its place, anyone
#: else's ``sandbox_exec``.
SHELL: Final = {
    "react": "execute",
    "react_deep": "execute",
    "deepagents": "execute",
    "openai_agents": "shell",
}


async def given_shell(w: World) -> None:
    """The harness gives an agent a shell by itself, in a working folder of the run's own (a
    deployment that allows commands here): its command runs there. Without it
    (``without=["code"]``) the agent is given none, and works on."""
    shell = SHELL.get(w.adapter, EXEC)
    if not w.on or w.adapter == "openai_agents":  # a scripted model calls no hosted tool
        o = (await w.go([Desk().lookup()], [("lookup", {"topic": "x"})])).succeeded()
        assert o.answer == "Done. facts about x", o.answer
        assert offered_names(w) or w.adapter == "function", "the model was never offered anything"
        assert (shell in offered_names(w)) is w.on, offered_names(w)
        assert not offered_names(w) & ({*SHELL.values(), EXEC} - {shell}), offered_names(w)
        return
    o = (await w.go([], [(shell, {"command": "echo shelled"})])).succeeded()
    assert "shelled" in o.text, o.answer
    assert w.adapter == "function" or shell in offered_names(w), offered_names(w)


async def recalled(w: World) -> None:
    """Memory's recall for the request comes with the context it pushes; without it
    (``without=["recall"]``) each context asks for none and the model searches memory itself
    (``recall: false`` while ``memory_search`` is the run's). A graph built with its tools is no
    exception: it is offered the run's tools with each model call, ``memory_search`` among them,
    and its calls are the harness's."""
    o = (await w.go([Desk().lookup()], [("lookup", {"topic": "contact"})])).succeeded()
    assert o.answer == "Done. facts about contact", o.answer
    if "memory" not in w.switched:
        return  # no memory to ask: World.verify checks no call was made
    asked = [c.body.get("recall", True) for c in w.memory_service.named("context")]
    assert asked, "no context was asked for"
    searching = not w.on
    assert set(asked) == ({False} if searching else {True}), asked
    if searching and w.adapter != "function":
        assert "memory_search" in offered_names(w), offered_names(w)


async def forget_said(w: World) -> None:
    """Forget by chat: what the user said, which the service refuses an agent, is asked about
    through the approval path and, approved, forgotten as the user — in every adapter."""
    if not w.on:
        return  # no memory tools: F42 checks none is offered
    w.memory_service.memories["mem_said"] = {
        "content": "I live at 12 Baker Street.",
        "memory_type": "SEMANTIC",
        "visibility": "PRIVATE",
        "user": USER,
        "current": True,
        "created_at": "2026-10-01T09:00:00Z",
        "supersedes": None,
        "superseded_by": None,
    }
    o = (await w.go([Desk().lookup()], [("memory_forget", {"id": "mem_said"})])).succeeded()
    asked = [p.tool_call.tool for p in o.pauses if p.tool_call is not None]
    assert asked == ["memory_forget"] and "mem_said" in o.pauses[0].question, o.pauses
    [forgot] = w.memory_service.named("forget")
    assert forgot.path["memory_id"] == "mem_said" and not forgot.scope.get("agent_id")
    assert not w.memory_service.memories["mem_said"]["current"]


async def records(w: World) -> None:
    d = Desk()
    plan: list[Call] = [("lookup", {"topic": "a"}), ("note", {"text": "b"})]
    o = (await w.go([d.lookup(), d.note()], plan, input="note it down")).succeeded()
    if not w.on:
        return  # nothing to record to: World.verify checks no call was made
    tools = [c.body["tool"] for c in w.memory_service.named("record_tool")]
    assert sorted(t for t in tools if t != CONFIRM[0]) == ["lookup", "note"], tools
    said = [m["content"] for c in w.memory_service.named("messages") for m in c.body["messages"]]
    assert "note it down" in said and o.answer in said, said
    verdicts = [
        c.body["verdict"]
        for c in w.memory_service.named("feedback")
        if c.body.get("source") == "system" and c.body.get("target_id") == o.run_id
    ]
    assert verdicts == ["confirm"], verdicts


async def decisions_fed_back(w: World) -> None:
    d = Desk()
    (await w.go([d.refund()], [("refund", {"order": "o1"})])).succeeded()
    decided = [
        c.body["verdict"]
        for c in w.memory_service.named("feedback")
        if c.body.get("target_kind") == "tool_call"
    ]
    if w.on:
        assert "approve" in decided, decided
    else:
        assert decided == []


async def hints(w: World) -> None:
    """Memory's tool hints name the tools that fit beside its context (those its ``## Tools``
    section does not name) and take none away: every tool is offered, memory on or off."""
    d = Desk()
    w.memory_service.candidates = ["lookup", CONFIRM[0]]
    w.memory_service.said_tools = []  # the service has nothing more to say of either
    tools = [
        d.lookup(),
        d.note(),
        d.refund(),
        d.parallel("t4", "read"),
        d.parallel("t5", "read"),
    ]
    (await w.go(tools, [("lookup", {"topic": "x"})])).succeeded()
    offered = w.models.offered() or w.claude_offered
    assert offered, "the model was never offered anything"
    assert all({"lookup", "note", "refund"} <= set(names) for names in offered), offered
    named = FITTING.split("{", 1)[0]
    if w.on:
        assert named in w.said(), "the tools that fit were never named"
    else:
        assert named not in w.said()


async def chains(w: World) -> None:
    """A two-tool chain (``find_sku``'s ``sku_id`` is ``get_stock``'s argument, as their
    schemas say): every model reads it in the tools' descriptions, and with the hints naming
    the first tool every tool stays offered."""
    d = Desk()
    w.memory_service.candidates = ["find_sku", CONFIRM[0]]
    tools = [
        d.find_sku(),
        d.get_stock(),
        d.note(),
        d.parallel("t4", "read"),
        d.parallel("t5", "read"),
    ]
    plan = [("find_sku", {"name": "blue mug"}), ("get_stock", {"sku_id": "SKU-7"})]
    (await w.go(tools, plan)).succeeded()
    assert d.ran("get_stock") == [{"sku_id": "SKU-7"}], d.done
    described = w.models.described | w.claude_described
    assert CHAIN in described.get("get_stock", ""), described
    assert CHAIN in described.get("find_sku", ""), described
    offered = w.models.offered() or w.claude_offered
    assert offered, "the model was never offered anything"
    assert all({"find_sku", "get_stock", "note"} <= set(names) for names in offered), offered


# --------------------------------------------------------------------------- gateway
async def key_tools(w: World) -> None:
    d = Desk()
    if not w.on:
        (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
        return
    o = (await w.go([d.lookup()], [(KEY_TOOL, {"q": "tides"})])).succeeded()
    assert "tides" in o.text, o.answer
    assert [r["status"] for r in o.results(KEY_TOOL)] == ["ok"]


async def mcp_servers(w: World) -> None:
    """An MCP server of the agent's own (a real one, over stdio): its read tool named
    ``<server>-<tool>`` and run; off with ``without={"mcp"}`` (the server not even started)."""
    d = Desk()
    server = mcp(stdio(sys.executable, str(MCP_SERVER)), name="notes")
    if "mcp" in w.without:
        o = (await w.go([d.lookup(), server], [("lookup", {"topic": "x"})])).succeeded()
        assert server._connection._task is None
        return
    o = (await w.go([d.lookup(), server], [("notes-read_note", {"path": "a.md"})])).succeeded()
    assert "note at a.md" in o.text, o.answer
    assert [r["status"] for r in o.results("notes-read_note")] == ["ok"]


#: An OpenAPI document of one read operation, served at ``http://erp.test``.
ERP_DOC: Final = {
    "openapi": "3.1.0",
    "servers": [{"url": "http://erp.test"}],
    "paths": {"/orders/{id}": {"get": {
        "operationId": "get_order",
        "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
    }}},
}  # fmt: skip


async def credentials(w: World) -> None:
    """``Harness(credentials=)``: the run's user's token on an ``openapi(...)`` call (every
    adapter calls it through the bridge), over the entry's fixed headers; never in the run's
    record."""
    sent: list[str] = []

    async def hook(run: Runtime, target: Target) -> dict[str, str]:
        return {"Authorization": f"Bearer t-{target.name}-{run.user}"}

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        return httpx.Response(200, json={"id": 7, "status": "shipped"})

    for process in (0, 1) if w.mode == "elsewhere" else (0,):
        w.harness(process).credentials = hook
    with respx.mock(assert_all_called=False, assert_all_mocked=False) as router:
        router.get("http://erp.test/orders/7").mock(side_effect=answer)
        erp = openapi(ERP_DOC, headers={"Authorization": "Bearer fixed"})
        o = (await w.go([Desk().lookup(), erp], [("get_order", {"id": "7"})])).succeeded()
    user = o.record.user_id or o.record.on_behalf_of  # a fired run's user is who it acts for
    assert sent == [f"Bearer t-erp.test-{user}"], sent
    assert "t-erp.test" not in json.dumps(o.record.model_dump(mode="json"))


async def mcp_asks(w: World) -> None:
    """An MCP server of the agent's own asks the person in the middle of a call (MCP
    elicitation): the run pauses as an ``ask`` does (a pick from the server's values is a
    choice), and the answer goes back to the server, whose call then ends."""
    d = Desk()
    server = mcp(stdio(sys.executable, str(MCP_ASKING_SERVER)), name="shop")

    def answer(interrupt: Any) -> tuple[str, Any]:
        if interrupt.reason is InterruptReason.CHOICE:
            return "answer", "L"
        return approve_all(interrupt)

    o = await w.go([d.lookup(), server], [("shop-order", {"item": "shirt"})], answer=answer)
    o.succeeded()
    asked = [p for p in o.pauses if p.reason is InterruptReason.CHOICE]
    assert [(p.question, p.options) for p in asked] == [("Which size of shirt?", ["S", "L"])]
    assert "ordered shirt in size L" in o.text, o.answer
    assert [r["status"] for r in o.results("shop-order")][-1:] == ["ok"]  # after the pause


async def mcp_resources(w: World) -> None:
    """An MCP server of the agent's own with resources: one read tool, its description the
    map of what there is, a resource read by its URI as any tool's result."""
    d = Desk()
    server = mcp(stdio(sys.executable, str(MCP_RESOURCES_SERVER)), name="docs")
    o = await w.go([d.lookup(), server], [("docs-read_resource", {"uri": "docs://handbook"})])
    o.succeeded()
    assert "Ship on Tuesdays." in o.text, o.answer
    assert [r["status"] for r in o.results("docs-read_resource")] == ["ok"]


async def prompts(w: World) -> None:
    d = Desk()
    system = [{"role": "system", "content": "You triage."}]
    w.fake_gateway.prompts = {"triage": [system]}
    if not w.on:
        (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
        return
    if w.adapter in ("react", "react_deep"):

        async def target(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
            w.fake_gateway.chat = PlannedChat(plan)
            w.fake_gateway.serve_models(w.monkeypatch)
            files = default_files() if w.adapter == "react_deep" else None
            given = ReAct(system_prompt=stored("triage"), model="local/small", backend=files)
            return given, tools

        o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})], target=target)).succeeded()
        assert {r.headers["x-bf-prompt-id"] for r in w.fake_gateway.completions} == {"p-triage"}
        assert o.answer == "Done. facts about x"
        return
    # every other framework reads it with h.prompt inside the run: pinned for the run (a
    # resumed attempt keeps the version it started with), and said (its event, its span)
    w.monkeypatch.setattr(bifrost, "REPOSITORY_TTL_SECONDS", 0.0)  # every lookup reads again
    read: list[str] = []
    sent: list[dict[str, str]] = []

    w.fake_gateway.prompts["triage"].append(system)  # a newer version since: 2

    async def built(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
        @tool(side_effects="read")
        async def instructions() -> str:
            """The team's instructions, and what a model request made now sends."""
            read.append((await h.prompt("triage")).text)
            sent.append(GatewayHeaders().now())
            w.fake_gateway.prompts["triage"].append(system)  # 3: a later attempt keeps 2
            return "read"

        return await w._built(w.adapter, h, [*tools, instructions], plan)

    o = (await w.go([d.lookup()], [("instructions", {})], target=built)).succeeded()
    pins = {(p["prompt"], p["version"]) for p in o.custom("prompt")}
    assert pins == {("triage", "2")}, o.custom("prompt")  # every attempt: the run's start's
    assert read == ["You triage."], read
    [request] = sent
    scope = {k: v for k, v in request.items() if not k.startswith(DIMENSION) and k != "traceparent"}
    assert scope == dict(NO_GATEWAY_TOOLS), scope
    # and the run's attribution (H6): its Bifrost dimensions, the user only as a hash
    assert request[f"{DIMENSION}run"] == o.run_id and request[f"{DIMENSION}agent"]
    assert request[f"{DIMENSION}user"] != USER and len(request[f"{DIMENSION}user"]) == 16
    if "tracing" in w.switched:  # the span current then (the tool's, in the run's trace) too
        trace_id = telemetry.trace_id_of(o.run_id)
        said = [
            dict(s.attributes or {})
            for s in w.spans()
            if s.context is not None and s.context.trace_id == trace_id
        ]
        assert any(a.get("trellis.prompt") == "triage@2" for a in said), said


class _Script:
    """A Code Mode meta-tool (what the gateway offers in place of many read-only tools)."""

    async def resolve(self) -> list[Tool]:
        spec = ToolSpec(name="executeToolCode", description="run a script", side_effects="read")

        async def run(args: dict[str, Any]) -> Any:
            return "printed"

        return [Tool(spec, run, feature="code_mode")]


async def code_mode(w: World) -> None:
    d = Desk()
    asked: list[str] = []

    async def logged(run_id: str, since: Any) -> list[Any]:
        from datetime import UTC, datetime
        from types import SimpleNamespace

        asked.append(run_id)
        nested = SimpleNamespace(
            id="l1",
            timestamp=datetime.now(UTC),
            name="wiki-search",
            arguments={"q": "x"},
            result="found",
            error=None,
            latency_ms=4,
        )
        return [nested]

    if not w.on:
        (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
        return
    for process in (0, 1):
        gateway = w.harness(process).gateway
        assert gateway is not None
        gateway.code_mode_calls = logged  # type: ignore[method-assign]
    o = (await w.go([_Script()], [("executeToolCode", {"code": "print(1)"})])).succeeded()
    assert asked == [o.run_id], asked
    recorded = [c.body["tool"] for c in w.memory_service.named("record_tool")]
    assert "wiki-search" in recorded, recorded  # the script's nested call, from the log


# --------------------------------------------------------------------------- evaluation
async def judges(w: World) -> None:
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
    seen = [c for c in w.judged if c.run_id == o.run_id]
    if w.on:
        [case] = seen
        assert case.output == o.answer and case.input == "do the task", case
    else:
        assert seen == []


async def grounding(w: World) -> None:
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
    verified = w.memory_service.named("verify")
    if w.on:
        assert [c.body.get("answer") or c.body.get("text") for c in verified] in (
            [o.answer],
            [None],
        ), [c.body for c in verified]
        assert len(verified) == 1
    else:
        assert verified == []


async def tracing(w: World) -> None:
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
    if not w.on:
        return
    names = [s.name for s in w.spans()]
    assert any(n.startswith("invoke_agent") for n in names), names
    assert "execute_tool lookup" in names, names
    del o


async def redaction(w: World) -> None:
    d = Desk()
    plan: list[Call] = [
        ("notify", {"email": EMAIL, "api_key": SECRET}),
        ("lookup", {"topic": "x"}),
    ]
    o = (await w.go([d.notify(), d.lookup()], plan)).succeeded()
    assert d.ran("notify") == [{"email": EMAIL, "api_key": SECRET}]  # the tool had them as is
    # traces mask credentials, and only credentials: personal data is the team's to mask
    spans = json.dumps([dict(s.attributes or {}) for s in w.spans()], default=str)
    assert SECRET not in spans, "a credential reached a trace"
    # everything else carries values as they are (what a user sees passes on_output hooks)
    verbatim = {
        "events": json.dumps([e.model_dump(mode="json") for e in o.events]),
        "memory tool records": json.dumps(
            [c.body for c in w.memory_service.named("record_tool")], default=str
        ),
    }
    if "memory" not in w.switched:
        del verbatim["memory tool records"]
    masked = [where for where, text in verbatim.items() if SECRET not in text]
    assert not masked, f"masked where values go as they are: {masked}"


# --------------------------------------------------------------------------- tools
async def a2a_tool(w: World) -> None:
    from fastapi import FastAPI

    async def greeter(input: Any, agent: Runtime) -> str:
        """Greets."""
        return f"hello {input}"

    url = "http://a2a.remote/agents/greeter"
    # the remote agent is served in the same tenant (a deployment's own agents call each other)
    memory = w.memory_service.client() if "memory" in w.switched else False
    remote_h = Harness(config=Settings(), runs=False, memory=memory, gateway=False)
    w.others.append(remote_h)  # closed with the world
    app = FastAPI()
    remote_h.wrap(greeter, id="greeter").serve_a2a(app, url)
    w.monkeypatch.setattr(
        a2a_client,
        "_http",
        lambda timeout: __import__("httpx").AsyncClient(
            transport=__import__("httpx").ASGITransport(app=app), base_url="http://a2a.remote"
        ),
    )
    o = (await w.go([a2a(url)], [("greeter", {"message": "world"})])).succeeded()
    assert o.answer == "Done. hello world", o.answer


# --------------------------------------------------------------------------- surfaces, modes
async def agui_surface(w: World) -> None:
    await events(w)
    run_id = w.outcomes[-1].run_id
    handle = w._current
    assert handle is not None and handle.http is not None
    from trellis.harness.agui.sse import decode

    surface = w.outcomes[-1].surface
    # from the start, and from the first attempt's end (past the id the INTERRUPT leaves
    # unused, into the next attempt's): what came after, no gap or repeat
    ended = next(n for n, e in surface if e["type"] == "RUN_FINISHED")
    for after in (0, ended):
        replay = await handle.http.get(f"/agui/runs/{run_id}/events", params={"after": after})
        assert decode(replay.text) == [(n, e) for n, e in surface if n > after], after


#: A tool the AG-UI client declares (a CopilotKit frontend action): the app runs it.
PICK_COLOR: Final = {
    "name": "pick_color",
    "description": "Ask the person to pick a color in the app.",
    "parameters": {"type": "object", "properties": {"hint": {"type": "string"}}},
}


async def frontend_tools(w: World) -> None:
    from trellis.harness.frontend import FRONTEND_TOOL

    def answer(interrupt: Any) -> tuple[str, Any]:
        if FRONTEND_TOOL in (interrupt.payload or {}):
            return "answer", "red"  # what the app's picker returned
        return approve_all(interrupt)

    plan: list[Call] = [("pick_color", {"hint": "warm"})]
    o = (await w.go([], plan, answer=answer, frontend={"tools": [PICK_COLOR]})).succeeded()
    [asked] = o.pauses
    assert asked.tool_call is not None and asked.tool_call.tool == "pick_color", asked
    assert asked.tool_call.args == {"hint": "warm"}
    assert o.answer == "Done. red", o.answer  # the model read the app's result
    events = [e for _, e in o.surface]
    started = [e for e in events if e["type"] == "TOOL_CALL_START"]
    assert started and started[0]["toolCallName"] == "pick_color", started
    paused = [e for e in events if e.get("outcome", {}).get("type") == "interrupt"]
    [entry] = paused[0]["outcome"]["interrupts"]
    assert entry["reason"] == FRONTEND_TOOL
    assert entry["toolCallId"] == started[0]["toolCallId"]


async def a2a_surface(w: World) -> None:
    await events(w)
    states = _a2a_states(w.outcomes[-1].surface)
    assert states[0] == "TASK_STATE_SUBMITTED" and states[-1] == "TASK_STATE_COMPLETED", states


async def scheduled(w: World) -> None:
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
    assert o.record.on_behalf_of == USER and o.record.metadata.get("schedule_id"), o.record


async def durable(w: World) -> None:
    d = Desk()
    o = (await w.go([d.note()], [("note", {"text": "x"})])).succeeded()
    ended = o.record
    assert ended.attempt >= 1 and ended.checkpoint is not None, ended
    # what is kept past its end is what it did (``trail.py``), never its state to resume from
    kept = await Journal.read(ended.checkpoint, w.store.artifacts, tenant=ended.tenant_id)
    assert kept.trail is not None and not kept.trajectory and kept.sandbox is None


def _a2a_states(responses: Sequence[Any]) -> list[str]:
    from a2a.types import TaskState

    found = []
    for response in responses:
        which = response.WhichOneof("payload")
        if which == "task":
            found.append(TaskState.Name(response.task.status.state))
        elif which == "status_update":
            found.append(TaskState.Name(response.status_update.status.state))
    return found


# --------------------------------------------------------------------------- the table
FIXED_ONLY: Final = {"function": NO_MODEL, "react": NO_MODEL}
STREAMING: Final = only_modes("stream", "agui", reason=NO_TEXT_OUTSIDE_STREAMS.reason)

FEATURES: Final[list[Feature]] = [
    Feature(
        "F60",
        "events: a run's numbered events, tool calls, announcements, its end",
        "F60, F02, F01",
        "always on (a listener: stream, AG-UI, A2A)",
        events,
        way2=NA(
            "by design: in Way 2 your code runs the agent, so its stream and events are its framework's own; the harness numbers the events of the runs it runs (Way 1)"
        ),
    ),
    Feature(
        "F02",
        "streamed text: the answer as text deltas",
        "F02",
        "always on when someone listens",
        streamed_text,
        adapters={"function": NO_MODEL},
        modes=STREAMING,
        way2=NA(
            "by design: in Way 2 your code runs the agent, so its stream and events are its framework's own; the harness numbers the events of the runs it runs (Way 1)"
        ),
    ),
    Feature(
        "F32",
        "governance tiers: read runs, write asks (once a conversation), irreversible asks",
        "F32",
        "always on; per tool through side_effects",
        tiers,
        way2=way2.tiers,
    ),
    Feature(
        "F33",
        "approval rules (approve_when) from the catalog",
        "F33",
        "an administrator's rule in the memory service's catalog (memory on)",
        approve_when,
        needs=frozenset({"memory"}),
        way2=way2.approve_when,
    ),
    Feature(
        "F36",
        "ask: a question pauses the run, the answer resumes it",
        "F36, F04",
        "explicit (current().ask in a tool)",
        ask,
        way2=way2.ask,
    ),
    Feature(
        "F36u",
        "ask_user: the model asks a structured question (a date), the answer is its result",
        "F36 (backlog: a structured ask_user)",
        "tools=[ask_user()]",
        ask_user_tool,
        way2=NA("ask_user is a harness tool: it asks through a harness run's pause"),
    ),
    Feature(
        "F36m",
        "ask_user: several picks among options, one recommended with why",
        "F36 (when and how to ask)",
        "tools=[ask_user()]",
        ask_user_choice,
        way2=NA("ask_user is a harness tool: it asks through a harness run's pause"),
    ),
    Feature(
        "F36f",
        "ask_user: several values asked at once are one form, the remembered ones filled in",
        "F36 (backlog: a multi-field ask_user)",
        "tools=[ask_user()] (fields=)",
        ask_user_form,
        way2=NA("ask_user is a harness tool: it asks through a harness run's pause"),
    ),
    Feature(
        "F36w",
        "an answer to an agent's question: an option handed back is that option, any other "
        "the user's words its model reads (ask_user, Claude's and Kimi's AskUserQuestion)",
        "F36 (answers in words)",
        "tools=[ask_user()]; Claude's and Kimi's own question tool",
        answered_in_words,
        way2=NA("an agent's question asks through a harness run's pause"),
        cells={
            (adapter, None, "schedule"): NA(
                "a fired run never waits on a question: Claude's is not offered, Kimi's is "
                "declined (test_claude.py, test_acp.py)"
            )
            for adapter in ("claude", "kimi")
        },
    ),
    Feature(
        "F36a",
        "ask_user by itself: a chat front end's run is given it with nothing declared",
        "F36 (backlog: ask_user where a person answers)",
        "on over serve_chat; off: without='ask'",
        ask_user_offered,
        needs=frozenset({"ask"}),
        modes=only_modes(
            "agui",
            reason="only a chat front end's run is known to have a person reading it: "
            "elsewhere the agent declares ask_user (F36u)",
        ),
        adapters={"langgraph": FIXED_GRAPH, "deepagents": FIXED_GRAPH},
        way2=NA("ask_user is a harness tool: it asks through a harness run's pause"),
    ),
    Feature(
        "F36o",
        "ask_user: asked once, though the model words the call differently when it makes it again",
        "F36, F23 (#203)",
        "tools=[ask_user()]",
        ask_once,
        way2=NA("ask_user is a harness tool: it asks through a harness run's pause"),
    ),
    Feature(
        "F04",
        "a rejected approval: the call never runs and the model reads why",
        "F04, F32",
        "always on",
        reject,
        way2=way2.reject,
    ),
    Feature(
        "F35",
        "framework-native approvals (HITL middleware, interrupt_on, needs_approval)",
        "F35",
        "the framework's own setting",
        native_approval,
        adapters={
            **dict.fromkeys(
                ("react", "react_deep"), NA("ReAct's approvals are the harness's own (F32)")
            ),
            "function": NA("a function target has no framework approvals"),
            "claude": NA(
                "G5 (can_use_tool, session resume) concerns Claude's built-in tools, which "
                "the scripted CLI cannot call: the live suite's"
            ),
            "kimi": NA(
                "Kimi's own permission requests are the run's governance (F32): it has no "
                "approval setting of its own to give"
            ),
        },
        modes={
            "elsewhere": NA("the graph's in-memory checkpointer is the pausing process's own"),
            "schedule": NA("a scheduled run's pause is the queued run's (covered by worker)"),
        },
        way2=NA("Way 2 recipes use the native approvals themselves (W2R)"),
    ),
    Feature(
        "F23",
        "journal: what ran before a pause is replayed, not run again",
        "F23",
        "automatic",
        journal,
        way2=NA("Way 2 continues from your framework's own checkpoint"),
    ),
    Feature(
        "F12",
        "a journal larger than a checkpoint is kept in segments",
        "F12",
        "automatic",
        large_journal,
        way2=NA("Way 2 keeps your framework's checkpoint (the artifacts API by hand)"),
    ),
    Feature(
        "F20",
        "per-tool timeout: a read past its time limit says so",
        "F20",
        "@tool(call_timeout=)",
        read_timeout,
        way2=way2.read_timeout,
    ),
    Feature(
        "F24",
        "unknown outcome: a write past its time limit is never run again",
        "F24",
        "automatic (a write's timeout)",
        unknown_outcome,
        way2=way2.unknown_outcome,
    ),
    Feature(
        "F21",
        "retries: a read is tried again after an error that may pass",
        "F21",
        "automatic",
        retries,
        way2=way2.retries,
    ),
    Feature(
        "F22",
        "idempotency key: a write gets its run's key",
        "F22",
        "automatic (current().idempotency_key)",
        idempotency,
        way2=NA(
            "by design: outside a harness run your code names the key of its own write; the runs SDK and the memory SDK take idempotency_key="
        ),
    ),
    Feature(
        "F05",
        "cancel: a running run stops, CANCELLED with its reason",
        "F05",
        "agent.cancel / handle.cancel / A2A tasks/cancel",
        cancel,
        way2=way2.cancel,
        way2_modes=("worker",),
    ),
    Feature(
        "F09",
        "run time limit: past it the run ends TIMEOUT",
        "F09",
        "h.wrap(run_timeout=) / run(run_timeout=)",
        run_timeout,
        way2=way2.run_timeout,
        way2_modes=("worker",),
    ),
    Feature(
        "F30p",
        "sub-agent: the adapter under test calls a child agent (a wrapped agent as a tool)",
        "F30",
        "opt-in (ReAct(subagents=[agent]))",
        subagent_parent,
        way2=NA(
            "by design: your code calls another agent with a2a(url)(...) (A2A), or runs it as plain code"
        ),
    ),
    Feature(
        "F30c",
        "sub-agent: the adapter under test is the child of a function parent",
        "F30",
        "opt-in (ReAct(subagents=[agent]))",
        subagent_child,
        way2=NA(
            "by design: your code calls another agent with a2a(url)(...) (A2A), or runs it as plain code"
        ),
    ),
    Feature(
        "F25r",
        "parallel calls: the reads of one turn run together",
        "F25",
        "automatic",
        parallel_reads,
        adapters={
            "function": NA("a function target runs its own calls (asyncio.gather)"),
            "claude": ONE_CALL_AT_A_TIME,
            "kimi": NA(
                "native: Kimi runs a turn's calls itself — its own reads and sub-agents together, "
                "the harness's tools (MCP, which declare nothing they touch) one after the other "
                "(N3)"
            ),
        },
        way2=NA("your framework runs its calls"),
    ),
    Feature(
        "F25w",
        "parallel calls: the writes of one turn run one at a time, in order",
        "F25",
        "automatic",
        parallel_writes,
        adapters={
            "function": NA("a function target runs its own calls"),
            "claude": ONE_CALL_AT_A_TIME,
            "langgraph": NA(
                "native: the graph runs a turn's calls its own way (N3); HarnessTools orders "
                "the writes (ReAct has it)"
            ),
            "deepagents": NA(
                "native: the graph runs a turn's calls its own way (N3); HarnessTools orders "
                "the writes (ReAct has it)"
            ),
            "openai_agents": NA("native: the framework runs a turn's calls its own way (N3)"),
        },
        way2=NA("your framework runs its calls"),
    ),
    Feature(
        "F25d",
        "repeated calls: a call a turn repeats (same tool, same arguments) runs once",
        "F25",
        "automatic where the harness reads the turn's calls (the tool node's state, the "
        "OpenAI Agents reply)",
        repeated_calls,
        adapters={
            "function": NA("a function target runs its own calls"),
            "claude": NA(
                "native: the CLI runs a turn's calls itself, and its MCP calls carry no call id "
                "to read the turn by"
            ),
            "kimi": NA(
                "native: Kimi runs a turn's calls itself, and its MCP calls carry no call id "
                "to read the turn by"
            ),
        },
        way2=NA("your framework runs its calls"),
    ),
    Feature(
        "F26",
        "large results: saved as a file, a head-and-tail preview read in pages (read_file)",
        "F26",
        "automatic: Deep Agents' FilesystemMiddleware (ReAct's given a backend, Deep Agents' by "
        "default); "
        "ReAct, middleware(), a create_agent graph without it, OpenAI Agents, Claude and Kimi: "
        "the same cut, kept in the run (tools.results)",
        large_result,
        adapters={
            "function": NA("a function target gets the whole result: it has no context to fill"),
        },
        way2=NA(
            "by design: a Way 2 caller's own code receives the whole result and decides what "
            "its model reads"
        ),
    ),
    Feature(
        "F26r",
        "large results: read to the last part (read_file from an offset), none out of reach",
        "F26",
        "automatic: read_file pages the kept result (tools.results), from any offset",
        large_result_read,
        adapters={
            "function": NA("a function target gets the whole result: it has no context to fill"),
            "react_deep": DEEP_AGENTS_KEEP_IT,
            "deepagents": DEEP_AGENTS_KEEP_IT,
        },
        way2=NA(
            "by design: a Way 2 caller's own code receives the whole result and decides what "
            "its model reads"
        ),
    ),
    Feature(
        "F26q",
        "large results: counted, summed, filtered and ranked by read-only SQL over every row "
        "(query_result), no sandbox needed",
        "F26",
        "automatic: query_result is offered with read_file once a result is kept (tools.query)",
        large_result_query,
        adapters={
            "function": NA("a function target gets the whole result: it has no context to fill"),
            "react_deep": DEEP_AGENTS_KEEP_IT,
            "deepagents": DEEP_AGENTS_KEEP_IT,
        },
        way2=NA(
            "by design: a Way 2 caller's own code receives the whole result and decides what "
            "its model reads"
        ),
    ),
    *(
        Feature(
            fid,
            f"large results to a UI tool ({kind}): data references filled with real rows",
            "F26",
            "automatic: a UI tool's argument {'trellis/rows': {ref, table, ...}} is filled at "
            "the one decision point (tools.bound)",
            flow(kind),
            adapters=VIEW_NA,
            way2=NA("a Way 2 caller's own code holds the whole result and fills its own UI"),
        )
        for fid, kind in (("F26v", "function"), ("F26vm", "mcp"), ("F26vo", "openapi"))
    ),
    Feature(
        "F26h",
        "large results to a UI tool: the owner's shape, rows one object deeper (plans.<id>."
        "allocation.rows), bound as a table",
        "F26",
        "automatic: a nested result's child tables (tools.query.json_parts)",
        flow("function", lifted=False),
        adapters={
            **{a: OWNER_SHAPE for a in ADAPTERS if a not in VIEW_NA},
            **VIEW_NA,
        },
        way2=NA("a Way 2 caller's own code holds the whole result and fills its own UI"),
    ),
    Feature(
        "F65",
        "context management: older results cleared past the window's share",
        "F65",
        "automatic in ReAct (native ContextEditingMiddleware, sized from context_window=)",
        context_management,
        adapters={
            "function": NA("a function target has no model context"),
            "langgraph": NATIVE_CONTEXT,
            "deepagents": NATIVE_CONTEXT,
            "openai_agents": OWN_CONTEXT,
            "openai_sandbox": OWN_CONTEXT,
            "claude": OWN_CONTEXT,
            "kimi": OWN_CONTEXT,
        },
        way2=NA("native middleware: a graph is built with it"),
    ),
    Feature(
        "F65f",
        "a request over the window made to fit: never a failure for its size",
        "F65",
        "automatic in ReAct and middleware() (FitWindow, from context_window= or the profile)",
        fits_the_window,
        adapters={
            a: NA("ReAct's and middleware()'s: add middleware() to a graph to have it")
            for a in (
                "function",
                "langgraph",
                "deepagents",
                "openai_agents",
                "openai_sandbox",
                "claude",
                "kimi",
            )
        },
        way2=NA("native middleware: a graph is built with it"),
    ),
    Feature(
        "F41",
        "memory push: the context reaches the model",
        "F41",
        "the memory service (MEMORY_URL / Harness(memory=))",
        push,
        needs=frozenset({"memory"}),
        adapters={"function": NA("checked by F41f: a function target reads agent.context")},
        way2=way2.push,
    ),
    Feature(
        "F41a",
        "memory push: nothing remembered for the question, the model is told so",
        "F41",
        "the memory service (its evidence status)",
        abstains,
        needs=frozenset({"memory"}),
        adapters={"function": NA("its code reads agent.context: no model is told anything")},
        way2=NA("the harness's note: Way 2 reads the service's evidence status itself"),
    ),
    Feature(
        "F41f",
        "memory push: a function target reads agent.context",
        "F41",
        "the memory service",
        push_function,
        needs=frozenset({"memory"}),
        adapters={
            a: NA("checked by F41 (what the model is sent)")
            for a in (
                "react",
                "react_deep",
                "langgraph",
                "deepagents",
                "openai_agents",
                "openai_sandbox",
                "claude",
                "kimi",
            )
        },
        way2=NA("checked by F41"),
    ),
    Feature(
        "F41q",
        "when and how to ask: the note reaches the model with the memory context (and with "
        "a question tool, F41t), once",
        "F41, F36",
        "the memory service (always with its context)",
        asking_note,
        needs=frozenset({"memory"}),
        adapters={"function": NA("its code reads agent.context: no model is told anything")},
        way2=NA("the harness's note: Way 2 builds its own context"),
    ),
    Feature(
        "F41t",
        "when and how to ask: the note reaches a model given a question tool, memory or none",
        "F41, F36",
        "tools=[ask_user()]; Claude's and Kimi's own question tool",
        asking_note_offered,
        adapters={"function": NA("its code reads agent.context: no model is told anything")},
        way2=NA("the harness's note: Way 2 builds its own context"),
    ),
    Feature(
        "F41s",
        "learned skills: what the agent learned reaches it with the context",
        "F41",
        "the memory service (its learned skills)",
        learned,
        needs=frozenset({"memory"}),
        way2=way2.learned,
    ),
    Feature(
        "F42",
        "memory pull: the memory tools are the agent's",
        "F42",
        "the memory service",
        pull,
        needs=frozenset({"memory"}),
        adapters={"function": NA("a function target calls the memory tools like any other (F43)")},
        way2=NA(
            "by design: agent_tools() returns JSON-schema tool specs every framework takes as they are, and call_agent_tool() runs them"
        ),
    ),
    Feature(
        "F42d",
        "memory pull: forgetting what the user said asks, then forgets it as them",
        "F42",
        "the memory service (its refusal names the user's statement)",
        forget_said,
        needs=frozenset({"memory"}),
        adapters={"function": NA("a function target calls memory_forget itself, as any tool")},
        way2=NA("the harness's approval path: Way 2 calls the service, which refuses the agent"),
    ),
    Feature(
        "F95",
        "schedules set in chat: the built-in schedule tools, the user's own",
        "F95",
        "built in while the run store schedules (a graph with its tools bound: h.schedule_tools()); off: without=['runs']",
        chat_schedules,
        needs=frozenset({"runs"}),
        way2=NA("Way 2 has no run store: your code calls runs.schedules itself"),
    ),
    Feature(
        "F96",
        "the user's runs across their chats: list_runs, how each stands and what each did, from the run store",
        "F95",
        "built in with the schedule tools (a graph with its tools bound: h.harness_tools()); off: without=['runs']",
        own_runs,
        needs=frozenset({"runs"}),
        way2=NA("Way 2 has no run store: your code lists runs.iterate itself"),
    ),
    Feature(
        "F97",
        "the harness's own shell: an agent is given one by itself, its command runs in the "
        "run's working folder",
        "F73",
        "built in where the deployment allows commands here (TRELLIS_HOST_EXECUTION=allow); "
        "off: without=['code']",
        given_shell,
        needs=frozenset({"code"}),
        adapters={
            a: NA(
                "its own shell (Claude Code's Bash, Kimi Code's Shell, a SandboxAgent's Shell "
                "capability): without=['code'] leaves it, as the agent's own (disallowed_tools, "
                "or no Shell capability, turns it off)"
            )
            for a in ("openai_sandbox", "claude", "kimi")
        },
        way2=NA("the harness's shell is given to a harness run: Way 2 calls sandbox() itself"),
    ),
    Feature(
        "F41r",
        "memory's recall: what memory ranks for the request comes with the context; off, the "
        "model searches memory itself",
        "F41",
        "the memory service (recall); off: without=['recall']",
        recalled,
        needs=frozenset({"memory", "recall"}),
        way2=NA("the harness's ask of the service: Way 2 calls memory.context(recall=) itself"),
    ),
    Feature(
        "F43",
        "memory records: transcript, tool calls, outcome",
        "F43",
        "the memory service",
        records,
        needs=frozenset({"memory"}),
        way2=way2.records,
    ),
    Feature(
        "F40",
        "a decision on a call is fed back to memory",
        "F40",
        "the memory service",
        decisions_fed_back,
        needs=frozenset({"memory"}),
        way2=way2.decided,
    ),
    Feature(
        "F28",
        "tool hints name the tools that fit; none is hidden",
        "F28",
        "automatic with memory: beside its context, on top of the run's tools",
        hints,
        needs=frozenset({"memory", "tool_search"}),
        adapters={"function": NO_MODEL},
        way2=NA(
            "by design: memory.tool_hints() ranks the tools; your code offers the ones it picks"
        ),
    ),
    Feature(
        "F28c",
        "tool chains: said in the descriptions, both tools offered with the hints",
        "F28",
        "the tools' schemas (a return annotation, an MCP outputSchema); with memory",
        chains,
        needs=frozenset({"memory", "tool_search"}),
        adapters={"function": NO_MODEL},
        way2=NA("by design: the descriptions are the toolbox's; your code offers the tools"),
    ),
    Feature(
        "F17",
        "the key's MCP tools (through the gateway)",
        "F17",
        "the gateway (LLM_GATEWAY=bifrost / Harness(gateway=))",
        key_tools,
        needs=frozenset({"gateway", "mcp"}),
        way2=way2.key_tools,
    ),
    Feature(
        "F18s",
        "MCP servers of the agent's own: a server over stdio, its tools governed and journaled",
        "N2",
        "ReAct(tools=[mcp(stdio(...))]) or mcp('https://...')",
        mcp_servers,
        way2=NA("Way 2 lists a server's tools with the MCP SDK itself, then calls them as tools"),
    ),
    Feature(
        "F18c",
        "Credentials for tools: the run's user's token on each call, over the fixed headers",
        "N2",
        "Harness(credentials=async (run, target) -> headers)",
        credentials,
        way2=NA("Way 2 builds its tools' clients itself, with the headers it chooses"),
    ),
    Feature(
        "F18e",
        "MCP elicitation: a server's question in a call pauses the run, the answer goes back",
        "N2",
        "automatic for mcp(...) servers (the client says it can be asked)",
        mcp_asks,
        way2=NA("Way 2 gives the MCP SDK's client an elicitation callback of its own"),
    ),
    Feature(
        "F18r",
        "MCP resources: a server's resources read by one tool whose description maps them",
        "N2",
        "automatic for mcp(...) servers that have resources",
        mcp_resources,
        way2=NA("Way 2 reads a server's resources with the MCP SDK's client itself"),
    ),
    Feature(
        "F19",
        "Code Mode: a script's nested calls are recorded from the gateway's log",
        "F19",
        "automatic with the gateway (and memory to record)",
        code_mode,
        needs=frozenset({"gateway", "memory", "mcp", "code_mode"}),
        way2=NA("Code Mode is the gateway's: Way 2 calls its meta-tools through bifrost-sdk"),
    ),
    Feature(
        "F49",
        "stored prompts: pinned per run and recorded",
        "F49",
        "ReAct(system_prompt=stored(...)) / h.prompt(...) with the gateway",
        prompts,
        needs=frozenset({"gateway"}),
        adapters={"function": NO_MODEL},
        way2=NA(
            "by design: your code reads the prompt from Bifrost's prompt repository itself (h.prompt is the Way 1 form)"
        ),
    ),
    Feature(
        "F55",
        "online judges score sampled runs",
        "F55",
        "h.wrap(judges=[...]) (llm_judge(sample=))",
        judges,
        needs=frozenset({"judges"}),
        way2=way2.judges,
    ),
    Feature(
        "F54",
        "grounding: the answer checked against its context",
        "F54",
        "a fixed share of runs, with memory",
        grounding,
        needs=frozenset({"grounding", "memory"}),
        way2=way2.grounding,
    ),
    Feature(
        "F57",
        "tracing: run and tool spans",
        "F57",
        "OTEL_EXPORTER_OTLP_ENDPOINT (an OTel provider)",
        tracing,
        needs=frozenset({"tracing"}),
        way2=NA(
            "by design: OpenTelemetry is the block: your code's own spans, which the SDKs continue (traceparent)"
        ),
    ),
    Feature(
        "F61",
        "redaction: credentials never reach a trace; the rest goes as it is",
        "F61",
        "always on",
        redaction,
        way2=way2.redaction,
    ),
    Feature(
        "F16",
        "a2a(): a remote A2A agent as a tool",
        "F16",
        "tools=[a2a(url)]",
        a2a_tool,
        way2=way2.remote_agent,
    ),
    Feature(
        "F62",
        "AG-UI: numbered events, the answer, a reconnect replays",
        "F62",
        "agent.serve_chat(app)",
        agui_surface,
        modes=only_modes("agui", reason="the AG-UI surface is its own mode"),
        way2=NA("Way 1 only by design (README: surfaces are the harness's)"),
    ),
    Feature(
        "F62t",
        "AG-UI frontend tools: offered, called, run by the app, its result read",
        "F62 (backlog: AG-UI frontend tools)",
        "RunAgentInput.tools",
        frontend_tools,
        modes=only_modes("agui", reason="frontend tools come with an AG-UI request"),
        adapters={
            "langgraph": FIXED_GRAPH,
            "deepagents": FIXED_GRAPH,
        },
        way2=NA("Way 1 only by design (README: surfaces are the harness's)"),
    ),
    Feature(
        "F63",
        "A2A: the task is the run, submitted to completed",
        "F63",
        "agent.serve_a2a(app, url)",
        a2a_surface,
        modes=only_modes("a2a", reason="the A2A surface is its own mode"),
        way2=NA("Way 1 only by design (README: surfaces are the harness's)"),
    ),
    Feature(
        "F06",
        "schedules: a schedule fires a run for its person",
        "F06",
        "agent.schedule(cron, user=, input=)",
        scheduled,
        modes=only_modes("schedule", reason="schedules are their own mode"),
        way2=way2.scheduled,
        way2_modes=("schedule",),
    ),
    Feature(
        "F03",
        "durable workers: a queued run is claimed and finished by a worker",
        "F03",
        "agent.start + a worker (RUNS_URL for agent-runs)",
        durable,
        modes=only_modes("worker", "elsewhere", reason="queued runs are the worker modes"),
        way2=way2.durable,
        way2_modes=("worker", "elsewhere"),
    ),
]


# --------------------------------------------------------------------------- hooks
class _Guard(Hooks):
    """The hooks the scenarios give: deny refunds, rewrite notes, ask before lookups, replace
    a quote's outcome; and every run and model call, noted."""

    def __init__(
        self, deny: bool = False, rewrite: bool = False, ask: bool = False, replace: bool = False
    ) -> None:
        self.deny, self.rewrite, self.ask, self.replace = deny, rewrite, ask, replace
        self.runs: list[tuple[str, str, str | None]] = []
        self.errors: list[str] = []

    async def on_run_start(self, run: Runtime) -> None:
        self.runs.append(("start", run.run_id, None))

    async def on_run_end(self, run: Runtime, result: Any) -> None:
        self.runs.append(("end", run.run_id, result.status.value))

    async def before_tool(self, call: ToolCall) -> Verdict:
        if self.deny and call.tool == "refund":
            return Deny("refunds are closed today")
        if self.rewrite and call.tool == "note":
            return Rewrite({"text": "[rewritten]"})
        if self.ask and call.tool == "lookup":
            return Ask("Look this up?")
        return None

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
        if self.replace and call.tool == "lookup":
            return outcome.model_copy(update={"output": "replaced by a hook"})
        return outcome

    async def on_error(self, stage: str, error: Exception) -> None:
        self.errors.append(stage)


async def hook_deny(w: World) -> None:
    d, guard = Desk(), _Guard(deny=True)
    o = (await w.go([d.refund()], [("refund", {"order": "o1"})], hooks=[guard])).succeeded()
    assert d.ran("refund") == [] and not o.pauses, (d.done, o.pauses)  # never ran, never asked
    assert "refunds are closed today" in o.text, o.answer


async def hook_rewrite(w: World) -> None:
    d, guard = Desk(), _Guard(rewrite=True)
    o = (await w.go([d.note()], [("note", {"text": "secret"})], hooks=[guard])).succeeded()
    assert d.ran("note") == [{"text": "[rewritten]"}], d.done
    assert o.answer == "Done. noted [rewritten]", o.answer


async def hook_ask(w: World) -> None:
    d, guard = Desk(), _Guard(ask=True)
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})], hooks=[guard])).succeeded()
    assert [p.question for p in o.pauses] == ["Approve lookup? Look this up?"] or (
        len(o.pauses) == 1 and "Look this up?" in o.pauses[0].question
    ), o.pauses
    assert d.ran("lookup") == [{"topic": "x"}]  # once, after the approval


async def hook_after(w: World) -> None:
    d, guard = Desk(), _Guard(replace=True)
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})], hooks=[guard])).succeeded()
    assert o.answer == "Done. replaced by a hook", o.answer


async def hook_runs(w: World) -> None:
    d, guard = Desk(), _Guard()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})], hooks=[guard])).succeeded()
    attempts = sorted({e.attempt for e in o.events})
    starts = [r for r in guard.runs if r[:2] == ("start", o.run_id)]
    ends = [r for r in guard.runs if r[:2] == ("end", o.run_id)]
    assert len(starts) == len(ends) == len(attempts), (guard.runs, attempts)
    assert ends[-1][2] == "SUCCESS"


# --------------------------------------------------------------------------- a run's own options
async def run_options_timeout(w: World) -> None:
    d = Desk()
    o = await w.go([d.hold(w.clocks.run_out)], [("hold", {})], run={"run_timeout": RUN_LIMIT})
    if o.status is not RunStatus.TIMEOUT:
        raise NotTimedOut((o.status, o.record.error))
    assert o.record.error is not None and o.record.error.code == "run_timeout", o.record.error
    assert o.record.timeout_seconds == RUN_LIMIT, o.record.timeout_seconds
    # it ran out in the tool (``RUN_LIMIT``)
    assert d.started.is_set() and d.ran("hold") == [], (d.started.is_set(), d.done)


async def run_options_queue(w: World) -> None:
    d = Desk()
    run = {"priority": 7, "concurrency_key": "nightly"}
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})], run=run)).succeeded()
    assert (o.record.priority, o.record.concurrency_key) == (7, "nightly"), o.record


async def run_options_without(w: World) -> None:
    d = Desk()
    o = (
        await w.go([d.lookup()], [("lookup", {"topic": "x"})], run={"without": ["memory"]})
    ).succeeded()
    assert not [e for e in o.events if e.type is RunEventType.CONTEXT_LOADED]
    mine = [c for c in w.memory_service.calls if c.scope.get("agent_run_id") == o.run_id]
    assert [c.name for c in mine if c.name in ("messages", "record_tool", "context")] == [], [
        c.name for c in mine
    ]


#: Each framework's own limit on a run's steps, set below what a plan of one call needs (and
#: what its error, or its warning, says), and set far above it.
TIGHT: Final[dict[str, tuple[dict[str, Any], str]]] = {
    # one step more than a model call: HarnessTools.before_model (a steered message, ADR 0005)
    "react": ({"recursion_limit": 4}, "the graph's recursion limit (4) was reached"),
    "react_deep": ({"recursion_limit": 4}, "the graph's recursion limit (4) was reached"),
    "middleware": ({"recursion_limit": 3}, "the graph's recursion limit (3) was reached"),
    "langgraph": ({"recursion_limit": 3}, "the graph's recursion limit (3) was reached"),
    "deepagents": ({"recursion_limit": 3}, "the graph's recursion limit (3) was reached"),
    # the SDK's MaxTurnsExceeded outcome, said as a step_limit warning and the budget's
    "openai_agents": ({"max_turns": 1}, "its turn limit (max_turns=1) was reached"),
    "openai_sandbox": ({"max_turns": 1}, "its turn limit (max_turns=1) was reached"),
    # Claude Code's own error_max_turns result, said as a step_limit warning and the budget's
    "claude": ({"max_turns": 1}, "the turn limit (1) was reached"),
    # Kimi's turn ended at loop_control.max_steps_per_turn: warned as Claude's is
    "kimi": ({"env": {"KIMI_LOOP_MAX_STEPS_PER_TURN": "1"}}, "the step limit (1) was reached"),
}
#: The adapters whose run ends ``PARTIAL`` at the framework's limit with what the agent said
#: (decision D1, docs/research/handoff/DECISIONS.md): Claude Code ends the query at
#: ``max_turns``, the OpenAI SDK raises ``MaxTurnsExceeded``, Kimi ends the turn at its step
#: limit, LangGraph raises ``GraphRecursionError`` at its ``recursion_limit`` (each graph
#: adapter's).
PARTIAL_AT_LIMIT: Final = frozenset(
    {
        "claude",
        "openai_agents",
        "openai_sandbox",
        "kimi",
        "react",
        "react_deep",
        "middleware",
        "langgraph",
        "deepagents",
    }
)
#: Of those, the ones whose run answers when the agent said nothing before the limit (the plan's
#: one step is a call with no text): each is asked once more to answer without tools, so a run
#: does not end with no answer — the OpenAI SDK's through its ``error_handlers["max_turns"]``
#: (openai-agents.md, Limits), Claude's and Kimi's in the same session (claude-agent-sdk.md,
#: kimi.md). The planned OpenAI model (its sandbox agent's too) and Kimi answer ("Done. " and the
#: last result read); the scripted Claude CLI calls again and meets the limit, so it says nothing.
#: The LangGraph world's graph has its planned answer in the state its last step left at the
#: recursion limit, and the run answers it — but where a run is continued elsewhere, whose plan
#: starts with one more call (``confirm``), the limit comes before the answer.
ANSWERED_AT_LIMIT: Final = frozenset({"openai_agents", "openai_sandbox", "kimi", "langgraph"})
ROOMY: Final[dict[str, dict[str, Any]]] = {
    "react": {"recursion_limit": 50},
    "react_deep": {"recursion_limit": 50},
    "middleware": {"recursion_limit": 50},
    "langgraph": {"recursion_limit": 50},
    "deepagents": {"recursion_limit": 50},
    "openai_agents": {"max_turns": 20},
    "openai_sandbox": {"max_turns": 20},
    "claude": {"max_turns": 20},
    "kimi": {"env": {"KIMI_LOOP_MAX_STEPS_PER_TURN": "50"}},
}


async def framework_options(w: World) -> None:
    """The framework's own limit reaches its run call: a run's own over its agent's (kept with
    its record — a scheduled run's with its schedule — for a resume and a worker), or — a
    surface — the agent's."""
    tight, said = TIGHT[w.adapter]
    d, plan = Desk(), [("lookup", {"topic": "x"})]
    if w.mode in ("run", "stream", "worker", "elsewhere", "schedule"):
        run = {"framework_options": tight}
        o = await w.go([d.lookup()], plan, run=run, framework_options=ROOMY[w.adapter])
        assert o.record.metadata.get("framework_options") == tight, o.record.metadata
    else:
        o = await w.go([d.lookup()], plan, framework_options=tight)
    if w.adapter in PARTIAL_AT_LIMIT:  # what it said up to the limit, and why it stopped
        assert o.status is RunStatus.PARTIAL, (o.status, o.answer)
        if w.adapter in ANSWERED_AT_LIMIT and (w.adapter, w.mode) != ("langgraph", "elsewhere"):
            assert o.answer is not None and o.answer.startswith("Done. "), o.answer
        else:
            assert o.answer is None, o.answer
        # each says a step_limit warning and the budget's: a run its agent's own limit stopped
        # reads alike on every adapter (docs/frameworks/*.md, "Limits")
        for code in ("budget", "step_limit"):
            warned = [m.get("message", "") for m in o.custom(WARNING) if m.get("code") == code]
            assert any(said in m for m in warned), (code, o.custom(WARNING))
        return
    assert o.status is RunStatus.ERROR and o.record.error is not None, o.status
    assert said in o.record.error.message, o.record.error.message


# --------------------------------------------------------------------------- sandboxes
async def sandboxed(w: World) -> None:
    provider = PausingSandboxes()
    plan: list[Call] = [
        ("sandbox_write", {"path": "a.txt", "content": "hello"}),
        ("refund", {"order": "o1"}),
        ("sandbox_exec", {"command": "cat a.txt"}),
    ]
    d = Desk()
    if w.adapter == "react_deep":  # ReAct's sandbox is its backend: its file tools, execute
        plan = [
            ("write_file", {"file_path": "/a.txt", "content": "hello"}),
            ("refund", {"order": "o1"}),
            ("execute", {"command": "cat /a.txt"}),
        ]

        async def boxed(h: Harness, tools: list[Any], plan: list[Call]) -> tuple[Any, list[Any]]:
            model = PlannedChat(plan)
            return ReAct(system_prompt="You work.", model=model, backend=sandbox(provider)), tools

        o = (await w.go([d.refund()], plan, target=boxed)).succeeded()
    else:
        o = (await w.go([sandbox(provider).tools(), d.refund()], plan)).succeeded()
    assert "hello" in o.text, o.answer
    assert len(provider.made()) == 1, provider.calls  # one sandbox, kept across the pause
    assert provider.calls[-1][0] == "delete" and not provider.boxes, provider.calls
    assert [c for c, _ in provider.calls].count("attach") >= 1, provider.calls


# --------------------------------------------------------------------------- the selection
async def selection(w: World) -> None:
    """One run that does a bit of everything (a read retried, a write and an irreversible call
    approved) under the cell's selection: what is on works together, what is off leaves no trace
    (``World.verify``, after every scenario)."""
    d = Desk()
    plan: list[Call] = [
        ("quote", {"sku": "A-1"}),
        ("note", {"text": "A-1 costs 7"}),
        ("refund", {"order": "o1"}),
    ]
    o = (await w.go([d.quote(), d.note(), d.refund()], plan)).succeeded()
    assert o.answer == "Done. refunded o1", o.answer
    assert d.quotes == 3 and d.ran("refund") == [{"order": "o1"}]
    assert [p.tool_call.tool for p in o.pauses if p.tool_call is not None] == ["note", "refund"]


SELECTION: Final = Feature(
    "SEL",
    "the selection: everything on works together, everything off leaves no trace",
    "Definition of done (selection)",
    "the switches (dimensions.SWITCHES)",
    selection,
    way2=NA("Way 2 selects by import: each block is used or not by your own code"),
)


async def versioned(w: World) -> None:
    d = Desk()
    o = (await w.go([d.lookup()], [("lookup", {"topic": "x"})])).succeeded()
    from tests.matrix.world import AGENT_TIMEOUT, VERSION

    assert o.record.agent_version == (VERSION if w.on else None), o.record.agent_version
    limit = AGENT_TIMEOUT if "agent_timeout" in w.switched else None
    assert o.record.timeout_seconds == limit, o.record.timeout_seconds


FEATURES.append(
    Feature(
        "F10",
        "the agent's version (and time limit) recorded with every run it starts",
        "F10, F09",
        "h.wrap(version=, run_timeout=) / OTEL_RESOURCE_ATTRIBUTES=service.version=",
        versioned,
        needs=frozenset({"version"}),
        way2=NA("RunStart.agent_version: your code sets it"),
    )
)

PER_RUN: Final = only_modes(
    "run",
    "stream",
    "worker",
    "elsewhere",
    "schedule",
    reason="a surface takes no per-run option: the agent's own (h.wrap) applies",
)
QUEUED: Final = only_modes(
    "worker",
    "elsewhere",
    "schedule",
    reason="a queue order is a queued run's: start and schedule take it",
)
TOOL_HOOK_ROWS: Final = (
    (
        "F71d",
        "hooks: before_tool denies a call (never run, the model reads why)",
        hook_deny,
        way2.hook_deny,
    ),
    ("F71w", "hooks: before_tool rewrites a call's arguments", hook_rewrite, way2.hook_rewrite),
    ("F71a", "hooks: before_tool asks a person first", hook_ask, way2.hook_ask),
    ("F71t", "hooks: after_tool replaces what the model reads", hook_after, way2.hook_after),
)
FEATURES.extend(
    [
        *(
            Feature(
                fid,
                title,
                "F71 (W6)",
                "h.wrap(hooks=[...]); Way 2 governed(hooks=)",
                scenario,
                way2=block,
            )
            for fid, title, scenario, block in TOOL_HOOK_ROWS
        ),
        Feature(
            "F71r",
            "hooks: on_run_start / on_run_end around every attempt",
            "F71 (W6)",
            "h.wrap(hooks=[...])",
            hook_runs,
            way2=NA("no run of the harness's in Way 2: your code has its own"),
        ),
        Feature(
            "F09r",
            "a run's own time limit: run/stream/start/schedule(run_timeout=)",
            "F09",
            "agent.run(..., run_timeout=)",
            run_options_timeout,
            modes=PER_RUN,
            way2=NA("RunStart.timeout_seconds: your code sets it (F09's Way 2 row)"),
        ),
        Feature(
            "F09q",
            "a queued run's own queue order: start/schedule(priority=, concurrency_key=)",
            "F09 (ADR 0006, 0007)",
            "agent.start/schedule(..., priority=, concurrency_key=)",
            run_options_queue,
            modes=QUEUED,
            way2=NA("RunStart/ScheduleSpec.priority: your code sets it (F09's Way 2 row)"),
        ),
        Feature(
            "F75r",
            "a run's own without=: memory off for one run, kept across its attempts",
            "F75 (G2)",
            "agent.run(..., without={...})",
            run_options_without,
            needs=frozenset({"memory"}),
            modes=PER_RUN,
            way2=NA("Way 2 selects by import"),
        ),
        Feature(
            "F70",
            "the framework's own run options: a run's over its agent's, kept across attempts",
            "F70 (G13)",
            "h.wrap(framework_options=) / agent.run(..., framework_options=)",
            framework_options,
            adapters={"function": NA("no framework run call: framework_options= is refused")},
            way2=NA("Way 2 calls the framework itself, with its own options"),
        ),
        Feature(
            "F73",
            "sandbox: write, exec across a pause, one sandbox per run, deleted at its end",
            "F73 (W7)",
            "sandbox(provider).tools() (ReAct: backend=sandbox()); sandbox() alone: Docker, "
            "else the run's own folder",
            sandboxed,
            way2=NA(
                "sandbox tools are harness tools: they run in a harness run (Way 1, with blocks)"
            ),
        ),
    ]
)
