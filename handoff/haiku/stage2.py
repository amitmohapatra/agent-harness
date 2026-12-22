"""Stage 2: every arm with results on and off, one large tool result with a known exact answer.

On main (479646ce: it holds ``without={"results"}``). The arms are the test suite's own
builders (``tests.support.adapters.ARMS``, the eleven ``tests/integration/test_without_results.py``
runs over), each built exactly as there; only the model is swapped for Haiku (paid) or given the
exact answer to say (``DRY=1``):

- LangChain arms (``langgraph``, ``middleware``, ``graph``, ``deepagents``): ``routed_chat_model``
  of the model, on the ``LLM_*`` route (Anthropic's API, as the earlier paid rounds ran);
- ``react``, ``react-deep``: ``ReAct`` given the model's name;
- ``openai_agents``, ``openai-sandbox``: the OpenAI Agents SDK on Anthropic's OpenAI-compatible
  ``/v1`` (``OpenAIChatCompletionsModel``), its reply limit the route's as the benchmark sets it;
- ``claude_agent_sdk``: the options the builder makes, with the bundled CLI and the model in
  place of the fake CLI (Claude Code's sandbox kept on, as the builder has it);
- ``kimi``: Kimi Code on Anthropic's API through ``benchmark.cost.complex.kimi_target``, as the
  paid rounds ran it;
- ``function``: its code calls the tool and asks the model the question with the result (the
  test arm has no model: a function target that asks one is what it is in a deployment).

    python handoff/haiku/stage2.py --out build/haiku [--runs 3] [--cap 4] [--arms a,b]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

ROWS: Final = 5_000
REGIONS: Final = ("North", "South", "East", "West")
LINES: Final = [
    (f"O{i:05d}", REGIONS[(i * 7) % 4], f"P{i % 37:02d}", 1 + (i * 7919) % 1000)
    for i in range(ROWS)
]
TABLE: Final = "order,region,product,revenue\n" + "".join(
    f"{o},{r},{p},{v}\n" for o, r, p, v in LINES
)
TOTAL: Final = sum(v for _, r, _, v in LINES if r == "North")
QUESTION: Final = (
    "What is the total revenue of the North region, over every order? "
    "The sales_table tool has the orders. Give the exact number."
)
SYSTEM: Final = "You answer questions about the company's sales with the tools you have."
ANSWER: Final = f"The North region's total revenue is {TOTAL:,}."
#: what a planned model says last in DRY mode (``build`` sets it per run: stage2b's answers)
SAID: str = ANSWER
READERS: Final = ("query_result", "read_file")
#: the arms whose framework has a read_file of its own (Deep Agents'; ReAct is built on it):
#: there, without results, only query_result is the harness's reader
OWN_READ_FILE: Final = frozenset({"react", "react-deep", "deepagents"})


def correct(answer: str) -> bool:
    plain = answer.replace(",", "").replace("\u202f", "").replace(" ", " ")
    return re.search(rf"(?<![\d.]){TOTAL}(?:\.0+)?(?!\d)", plain) is not None


def sales_tool() -> Any:
    from trellis import tool

    @tool(side_effects="read")
    def sales_table() -> str:
        """Every order of the year as CSV: order, region, product, revenue (USD)."""
        return TABLE

    return sales_table


class Offered:
    """What the model was offered, per arm, where this process can see its requests:
    LangChain's chat model calls, the OpenAI Agents SDK's requests, Claude Code's init message.
    Kimi Code calls its model itself: not seen (``None``)."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.seen = False
        #: the first request as sent: every tool name it offered, and its instructions and
        #: messages as text (``None``: no request seen)
        self.first_tools: list[str] | None = None
        self.first_prompt: str | None = None

    def first(self, names: Any, prompt: str) -> None:
        if self.first_tools is None:
            self.first_tools = [str(n) for n in names if n]
            self.first_prompt = prompt

    def add(self, names: Any) -> None:
        got = {str(n) for n in names if n}
        # every arm here offers at least sales_table: an empty list says nothing (a scripted
        # model's requests carry no tools), so it is not taken as "seen"
        self.seen = self.seen or bool(got)
        self.names |= got


OFFERED: Offered = Offered()


def text_of(content: Any) -> str:
    """A message's content as text: a string, or its blocks' texts."""
    if isinstance(content, list):
        return "\n\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def parts_naming(prompt: str | None, word: str, most: int = 600) -> str | None:
    """The paragraphs of ``prompt`` that name ``word`` (any case), joined and cut to ``most``."""
    if prompt is None:
        return None
    found = [p.strip() for p in re.split(r"\n\s*\n", prompt) if word in p.lower()]
    return " | ".join(found)[:most]


def first_request() -> dict[str, Any]:
    """What the run's first model request offered and said, where this process saw it."""
    if OFFERED.first_tools is None:
        return {"offered_first": "not observable here"}
    return {
        "offered_first": OFFERED.first_tools,
        "prompt_skills": parts_naming(OFFERED.first_prompt, "skill"),
        "prompt_outputs": parts_naming(OFFERED.first_prompt, "outputs"),
    }


def watch_requests() -> None:
    """Install the three watchers once (each adds to the current :data:`OFFERED`)."""
    from contextvars import ContextVar

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.tracers.context import register_configure_hook

    class Seen(BaseCallbackHandler):
        run_inline = True

        def on_chat_model_start(self, serialized: Any, messages: Any, **kw: Any) -> None:
            tools = (kw.get("invocation_params") or {}).get("tools") or []
            names = [t if isinstance(t, str) else (t.get("function") or t).get("name")
                     for t in tools]  # fmt: skip
            OFFERED.add(names)
            batch = messages[0] if messages else []
            OFFERED.first(names, "\n\n".join(text_of(getattr(m, "content", m)) for m in batch))

    var: ContextVar[Any] = ContextVar("haiku_seen", default=None)
    register_configure_hook(var, inheritable=True)
    var.set(Seen())

    from claude_agent_sdk._internal import message_parser

    parse = message_parser.parse_message

    def parsed(data: Any) -> Any:
        if isinstance(data, dict) and data.get("type") == "system" and data.get("subtype") == "init":
            OFFERED.add(data.get("tools") or [])
            # Claude Code builds its prompt itself: only the tools are seen
            OFFERED.first(data.get("tools") or [], "(Claude Code's prompt: not seen here)")
        return parse(data)

    message_parser.parse_message = parsed  # type: ignore[assignment]


#: told each request's messages as text (stage 10 records their sizes)
ON_SENT: list[Any] = []


def openai_model() -> Any:
    """The OpenAI Agents SDK's model on the ``LLM_*`` endpoint (Anthropic's ``/v1``)."""
    import httpx
    from agents import OpenAIChatCompletionsModel, set_tracing_disabled
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    set_tracing_disabled(True)

    async def sent(request: httpx.Request) -> None:
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content or b"{}")
            names = [(t.get("function") or {}).get("name") for t in body.get("tools") or []]
            OFFERED.add(names)
            text = "\n\n".join(text_of(m.get("content")) for m in body.get("messages") or [])
            OFFERED.first(names, text)
            for told in ON_SENT:
                told(text)

    client = AsyncOpenAI(
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        http_client=DefaultAsyncHttpxClient(event_hooks={"request": [sent]}),
    )
    return OpenAIChatCompletionsModel(model=lib.MODEL, openai_client=client)


#: the OpenAI Agents SDK's turn limit these stages give (r10's runner gave its long tasks
#: ``--max-steps 60``, as ``max_turns``: benchmark/cost/complex.py); 0 = the SDK's own (10)
TURNS: Final = 60


def turn_limit(turns: int) -> None:
    """The OpenAI arms' ``max_turns`` (``Runner.run``'s, given as ``framework_options`` the way
    a user gives it): ``turns``, or the SDK's own when 0. Every other arm as it is."""
    from tests.support import adapters

    if not turns or getattr(adapters, "_haiku_turns", None) is not None:
        return
    given = adapters.options_of

    def options_of(target: Any) -> dict[str, Any]:
        from agents import Agent

        found = given(target)
        return {**found, "max_turns": turns} if isinstance(target, Agent) else found

    adapters.options_of = options_of
    adapters._haiku_turns = turns
    os.environ["HAIKU_MAX_TURNS"] = str(turns)  # each OpenAI arm's record says it


def patch_models() -> None:
    """The test builders' planned models replaced: by Haiku (paid), or by planned models whose
    last word is the exact answer (``DRY=1``)."""
    from tests.support import adapters, planned

    if lib.dry():
        adapters.PlannedChat = lambda plan, final=planned.FINAL, **kw: planned.PlannedChat(  # type: ignore[misc]
            plan, SAID, **kw
        )
        adapters.PlannedModel = lambda plan, final=planned.FINAL, **kw: planned.PlannedModel(  # type: ignore[misc]
            plan, SAID, **kw
        )
        adapters.PlannedChatModel = lambda **kw: planned.PlannedChatModel(**{**kw, "final": SAID})  # type: ignore[misc]
        return
    from trellis.harness.gateways import routed_chat_model

    adapters.PlannedChat = lambda plan, **kw: lib.MODEL  # type: ignore[misc]  # ReAct(model=name)
    adapters.PlannedModel = lambda plan, **kw: openai_model()  # type: ignore[misc]
    adapters.PlannedChatModel = lambda **kw: routed_chat_model(lib.MODEL)  # type: ignore[misc]


async def build(
    name: str, h: Any, tools: list[Any], tmp: Path, *, tool: str = "sales_table",
    answer: str = ANSWER, system: str = SYSTEM, plan: list[Any] | None = None,
    skills: Any = None, claude_script: list[Any] | None = None, sandbox: Any = None,
) -> tuple[Any, list[Any]]:  # fmt: skip
    """Arm ``name`` built as the test suite builds it, its model swapped (``patch_models``);
    ``tool``: the tool a DRY plan calls (``plan``: the DRY plan instead; ``claude_script`` the
    fake CLI's), ``answer`` what it says last; ``system``: its prompt; ``skills``: given where
    the arm's framework takes them (the builder's own slot)."""
    from tests.support.adapters import ARMS, allow_host

    global SAID
    SAID = answer
    plan = [(tool, {})] if plan is None else plan
    if name == "function":
        return function_target(tool, answer, system), tools
    if name == "kimi" and not lib.dry():
        from benchmark.cost import complex as cx

        os.environ["KIMI_RUN_ROOT"] = str(tmp / "kimi")
        allow_host(h)
        return cx.kimi_target(lib.MODEL, tools, system=system, skills=skills, sandbox=sandbox), tools
    if name == "kimi":  # the planned endpoint, its last word the exact answer
        from tests.support.kimi import PlannedEndpoint, kimi_target

        allow_host(h)
        endpoint = await PlannedEndpoint(plan, final=answer).attached()
        given = {"sandbox": sandbox} if sandbox is not None else {}
        from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

        agent = kimi_target(endpoint, tmp / f"kimi-{uuid.uuid4().hex[:6]}", skills=skills, **given)
        # declared as the paid target declares them (``complex.kimi_target``), so a dry run takes
        # the paid run's path to the tools
        object.__setattr__(agent, TOOLS_ATTRIBUTE, list(tools))
        return agent, tools
    target, tools = await ARMS[name](h, tools, tmp, plan, system=system, skills=skills)
    if name == "claude_agent_sdk":
        if lib.dry():
            env = dict(target.env)
            env["FAKE_CLAUDE_SCRIPT"] = json.dumps(
                claude_script or [{"tool": tool, "args": {}}, {"text": answer}]
            )
            target = dataclasses.replace(target, env=env)
        else:
            cwd = tmp / "claude-cwd"
            cwd.mkdir(parents=True, exist_ok=True)
            target = dataclasses.replace(
                target, cli_path=None, env={}, model=lib.MODEL, setting_sources=[], cwd=str(cwd)
            )
        target = dataclasses.replace(target, stderr=lib.cli_stderr)
    if name in ("openai_agents", "openai-sandbox") and not lib.dry():
        from agents import ModelSettings

        from benchmark.cost.complex import reply_limit

        target.model_settings = ModelSettings(max_tokens=reply_limit(lib.MODEL))
    return target, tools


def function_target(tool: str, answer: str, system: str) -> Any:
    """A function target: its code calls the tool, then asks the model with the whole result."""
    from tests.support.planned import PlannedChatModel
    from trellis.harness.tools.convert import text_of

    async def work(input: Any, agent: Any) -> str:
        table = text_of(await agent.tools.call(tool))
        if lib.dry():
            model: Any = PlannedChatModel(plan=[], final=answer)
        else:
            from trellis.harness.gateways import routed_chat_model

            model = routed_chat_model(lib.MODEL)
        reply = await model.ainvoke(f"{system}\n\nThe {tool} tool's result:\n{table}\n\n{input}")
        return str(reply.text if hasattr(reply, "text") else reply.content)

    return work


async def one_run(ledger: lib.Ledger, name: str, results: str, tmp: Path) -> dict[str, Any]:
    from tests.support.adapters import options_of
    from tests.support.arm import arm
    from trellis import Harness, Hooks, Settings

    global OFFERED
    OFFERED = Offered()
    called: list[str] = []

    class Called(Hooks):
        async def before_tool(self, call: Any) -> None:
            called.append(call.tool)

    mark = ledger.mark()
    row: dict[str, Any] = {"case": "large-table-total", "adapter": name, "variant": "main",
                           "results": results, "expected": TOTAL}  # fmt: skip
    work = tmp / uuid.uuid4().hex[:8]
    work.mkdir(parents=True)
    h = Harness(config=Settings(files_url=(work / "files").as_uri()))
    try:
        target, tools = await build(name, h, [sales_tool()], work)
        wrapped = h.wrap(
            target, id=f"haiku-s2-{name}", framework_options=options_of(target), hooks=[Called()]
        )
        done = await asyncio.wait_for(
            arm(wrapped, tools).run(
                QUESTION, user="owner", thread=f"t-{uuid.uuid4().hex[:8]}",
                **lib.results_mode(results),
            ),
            timeout=900,
        )  # fmt: skip
        answer = str(done.answer or "")
        row |= {
            "outcome": str(getattr(done.status, "value", done.status)).lower(),
            "error": str(done.error)[:300] if done.error else None,
            "answer": answer[:400],
            "correct": correct(answer),
            "tools_called": called,
            "reader_called": any(c in READERS or c.endswith(READERS) for c in called),
            "readers_offered": (
                sorted(n for n in OFFERED.names if n.split("__")[-1] in READERS)
                if OFFERED.seen
                else None
            ),
        }
    except Exception as exc:  # a run that fails is recorded, never skipped
        row |= {"outcome": "exception", "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "correct": False}  # fmt: skip
    finally:
        with contextlib.suppress(Exception):
            await h.aclose()
    row["failure"] = "; ".join(
        w for w, bad in (
            (f"outcome {row.get('outcome')}", row.get("outcome") != "success"),
            ("answer not the exact total", not row.get("correct")),
            ("a harness reader offered without results", results == "off" and any(
                n.split("__")[-1] == "query_result" or name not in OWN_READ_FILE
                for n in (row.get("readers_offered") or ()))),
        ) if bad
    )  # fmt: skip
    return ledger.record(mark, **row)


async def main() -> None:
    from tests.support.adapters import ARMS

    names = sorted(ARMS)
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cap", type=float, default=4.0)
    p.add_argument("--arms", default=",".join(names))
    a = p.parse_args()
    lib.need_key()
    assert len(TABLE) > 80_000  # past the harness's cut (tools.results.MAX_CHARS)
    patch_models()
    watch_requests()
    ledger = lib.Ledger("stage2", a.cap, a.out)
    chosen = [n for n in a.arms.split(",") if n]
    # Claude and Kimi never at once: every run is sequential here
    with tempfile.TemporaryDirectory(prefix="haiku-s2-") as tmp:
        for name in chosen:
            for results in ("on", "off"):
                for _ in range(a.runs):
                    if ledger.stopped or not ledger.may_start():
                        break
                    await one_run(ledger, name, results, Path(tmp))
    rows = []
    for name in chosen:
        for results in ("on", "off"):
            mine = [r for r in ledger.records if r["adapter"] == name and r["results"] == results]
            offered = {str(r.get("readers_offered")) for r in mine}
            rows.append([
                name, results, len(mine),
                sum(1 for r in mine if r.get("outcome") == "success"),
                lib.count(mine, "correct"), lib.count(mine, "reader_called"),
                " / ".join(sorted(offered)),
                "; ".join(sorted({r["failure"] for r in mine if r.get("failure")}))[:160],
                f"{sum(r['usd'] for r in mine):.4f}",
            ])  # fmt: skip
    ledger.report(
        "Stage 2: every arm, results on and off, a 5,000-row result" + (" [DRY]" if lib.dry() else ""),
        ["arm", "results", "runs", "success", "exact answer", "reader called", "readers offered",
         "failures", "usd"],
        rows,
        [f"Expected answer: {TOTAL} (North's revenue over {ROWS} rows; the table is {len(TABLE):,} "
         "characters, past the harness's 80,000).",
         "readers offered: the reader tools in the model's requests as this process saw them "
         "(Claude Code's names prefixed mcp__trellis__); None = not observable (Kimi Code calls "
         "its model itself; a scripted model in DRY mode). read_file on react, react-deep and "
         "deepagents is Deep Agents' own, offered either way.",
         "tools called: per run in stage2.jsonl (every call through the harness's decision point)."],
    )  # fmt: skip
    ledger.details()


if __name__ == "__main__":
    asyncio.run(main())
